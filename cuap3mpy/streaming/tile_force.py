"""Tile PM: the octant as one ratio-2 patch, ``F = D_1 (K rho) + D_2 (W - R rho)``.

On the tile's local-periodic box (``n`` cells of dx, the tile Config)
the child law K is the production BCC18 root operator at dx and the
root law R the same operator at 2 dx (``PotentialSolver`` at N = n and
n/2).  W is the tile's window of the streamed global N/2 potential
grids (``RootPM.blocks[t][phase]``), on the same 2 dx lattice as R rho:
the global node at the tile corner is the tile's node 0.  D_1 / D_2 are
the BCC18 gathers at the two spacings, so per tile

    v += dt * [D_1 (K rho) + D_2 (W - R rho)],

two deposits per level, two potential solves, two gathers.  Telescoped
exactly as in ``patch``: the parent read of R rho is what the global
root gave these sources on the local box, and the coarse TSC deposit is
the mask-weighted fine one, so K replaces R inside the tile.  What
remains is K - R of sources beyond the ghost zone (and of the local
box's images): 2026-12-01 prototype vs the resident root at N, pad 4,
rms 1.9e-6 of |F|, p99 1.3e-4 within 1 dx of the ghost face, at the
quantization floor beyond 12 dx.

The 2 dx read counts cells from ``corner / 2`` on the N/2 mesh of the
same integers; tile corners are even because N/2 and ``tiles.pad`` are.
Ghost particles ride along in ``P`` as mass sources; their kicks land in
placeholder velocities the caller drops.
"""

from dataclasses import replace

import cupy as cp

from ..core.particles import Particles
from ..gravity.root_pm import (
    PotentialSolver, allocate_grid, deposit_tsc, gather_kick_bcc18)


class TilePM:
    """Child-minus-root BCC18 PM on one tile, applied as impulses."""

    def __init__(self, cfg, tiles):
        n = tiles.n
        # The solvers' box is the tile, at dx and at 2 dx.
        self.cfg = replace(cfg, N=n, box_size=n * cfg.dx)
        self.cfg_root = replace(self.cfg, N=n // 2)
        # The particles' view at 2 dx: the global N/2 mesh.
        self.cfg_coarse = replace(cfg, N=cfg.N // 2)
        self.child = PotentialSolver(self.cfg)
        self.root = PotentialSolver(self.cfg_root)
        # Two compact root windows (one per phase), uploaded on h2d while
        # the child solves.  They are lazy so the N = 1008 IC does not
        # carry them.
        self.windows = [None, None]
        self.h2d = cp.cuda.Stream(non_blocking=True)

    def kick(self, P, blocks, dt, pf):
        """v += dt * (D_1 K rho + D_2 (W - R rho)) for every particle of
        the tile; ``blocks[phase]`` are its host windows of the global
        root potential (``RootPM.blocks[t]``)."""
        # The pool is stream-ordered: a buffer handed out here may have
        # been freed under compute work still queued (and the previous
        # tile's parent read is queued too), so h2d starts only after
        # everything enqueued so far.
        for phase in range(2):
            if self.windows[phase] is None:
                self.windows[phase] = cp.empty(blocks[phase].shape,
                                               dtype=cp.float32)
        compute = cp.cuda.get_current_stream()
        ready = cp.cuda.Event()
        ready.record(compute)
        self.h2d.wait_event(ready)
        for phase in range(2):
            self.windows[phase].set(blocks[phase], stream=self.h2d)
        upload_done = cp.cuda.Event()
        upload_done.record(self.h2d)

        phi = self.potential(P, self.child, self.cfg, pf)
        gather_kick_bcc18(P, phi[0], phi[1], dt)
        del phi

        Q = Particles(self.cfg_coarse)
        Q.corner = (P.corner[0] // 2, P.corner[1] // 2, P.corner[2] // 2)
        Q.pos = P.pos
        Q.vel = P.vel
        Q.n = P.n
        Q.dv = P.dv
        phi = self.potential(Q, self.root, self.cfg_root, pf)
        nr = 2 * self.cfg_root.N
        compute.wait_event(upload_done)
        for phase in range(2):
            parent = phi[phase][..., :nr]
            cp.subtract(self.windows[phase], parent, out=parent)
        gather_kick_bcc18(Q, phi[0], phi[1], dt)
        del phi, Q

    def potential(self, P, solver, cfg, pf):
        """Both interlaced potential grids of ``P`` on one tile lattice."""
        spectra = []
        for phase in range(2):
            rho = allocate_grid(cfg)
            deposit_tsc(P, rho, phase)
            spectra.append(solver.density_hat(rho))
        return solver.potential(spectra[0], spectra[1], pf)

    def free(self):
        """Drop FFT workspaces and the root windows."""
        self.h2d.synchronize()
        self.windows = [None, None]
        self.child.free()
        self.root.free()
