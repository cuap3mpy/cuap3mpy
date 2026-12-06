"""The core solve: child S rho minus parent (1 - w) S8 (c rho) on
selected dense cells.

Selected cells merge into aligned blocks (``merge_blocks``): a 4- or 2-cell
cube whose selected fraction reaches one half is solved as ONE local
mesh — the halo is shared, so the FFT volume per cell shrinks — and
the leftovers solve alone.  Grouping changes the force only through
the halo truncation: a big block keeps in-block sources at 0.5-2 dx
that a single solve drops as dead, so merged is the slightly MORE
complete evaluation (A/B gap ~1e-4 of the median force, measured with
the pre-BCC18 root and not re-measured since; the same tail class as
the halo margin itself).

Per block: deposit both interlaced branches (sources restricted to
selected cells — ownership is symmetric), then the patch's spectral
solve (``..patch.solver.potential``) with the core's two laws: the
residual potential on the fine mesh and the q8 law's fluctuating part
on the folded density, one fused gather of child minus parent.
"""

import cupy as cp

from ....core.dither import CORE
from ..mesh import deposit, gather_kick_bcc18
from ..patch.solver import potential
from .fit import q
from .kernel import load_kernel, tlist


def merge_blocks(selmask, N):
    """Aligned-block merge of the selected cells: size -> (n, 3) zyx
    origins.  Largest size first; a claimed block's cells leave the
    pool.  N must divide by the largest size."""
    grid = selmask.reshape(N, N, N).copy()
    origins = {}
    for t in tlist[::-1]:
        if t == 1:
            origins[1] = cp.argwhere(grid).astype(cp.int32)
            break
        counts = grid.reshape(
            N // t, t, N // t, t, N // t, t).sum(axis=(1, 3, 5))
        won = counts.astype(cp.int32) * 2 >= t ** 3
        origins[t] = (cp.argwhere(won) * t).astype(cp.int32)
        keep = cp.repeat(cp.repeat(cp.repeat(
            won, t, 0), t, 1), t, 2)
        grid[keep] = 0
    return origins


class CoreSolver:
    """The core runtime: residual minus the parent's fluctuation, per block."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.kernels = load_kernel()
        self.batch = cfg.patch_batch
        self.workspace = None

    def select(self, cells, covered):
        """Covered cells whose occupancy clears the core threshold."""
        counts = cells.offsets[1:] - cells.offsets[:-1]
        mask = (counts > self.cfg.core_fft_threshold) & (covered != 0)
        return cp.nonzero(mask)[0].astype(cp.int32, copy=False)

    def kick(self, cells, selected, vel, scale, dt,
             time_code=None, active=None):
        """Kick selected cells, optionally with per-target intervals.

        ``active`` (flat (N**3,) uint8) marks the cells that hold a kicked
        target; a block without one is skipped.  The blocks are still
        merged from all selected cells, so a kept block's force is the
        one the full call gives."""
        if self.workspace is None:
            # Workspace sized for a batch of the smallest boxes;
            # larger blocks batch proportionally fewer.  It must still
            # hold one largest block when patch_batch is small (tests).
            n0 = self.kernels[1].box
            nmax = self.kernels[tlist[-1]].box
            n = max(self.batch * 2 * n0 ** 3, 2 * nmax ** 3)
            self.workspace = cp.empty(n, dtype=cp.float32)
        N = cells.N
        selmask = cp.zeros(N ** 3, dtype=cp.uint8)
        selmask[selected] = 1
        origins = merge_blocks(selmask, N)
        if active is not None:
            hit = (selmask & active).reshape(N, N, N)
            for t in tlist:
                blocks = hit.reshape(
                    N // t, t, N // t, t, N // t, t).max(axis=(1, 3, 5))
                o = origins[t]
                origins[t] = o[blocks[o[:, 0] // t, o[:, 1] // t,
                                      o[:, 2] // t] != 0]

        for t in tlist[::-1]:
            kernel = self.kernels[t]
            step = max(1, self.workspace.size // (2 * kernel.box ** 3))
            for start in range(0, origins[t].shape[0], step):
                self.batch_kick(
                    kernel, cells, selmask,
                    origins[t][start:start + step], vel, scale, dt,
                    time_code)

    def batch_kick(self, kernel, cells, selmask, origins, vel, scale, dt,
                   time_code=None):
        nb = origins.shape[0]
        box = kernel.box
        rho = self.workspace.reshape(-1)[:nb * 2 * box ** 3].reshape(
            nb, 2, box, box, box)
        rho.fill(0.0)
        deposit(cells, selmask, origins, rho,
                q, q // 2, 0)
        phi, phi1 = potential(rho, kernel)
        gather_kick_bcc18(
            cells, selmask, origins, phi, phi1, vel, scale, dt,
            q, q // 2, kernel.ratio, CORE, time_code=time_code)

    def free(self):
        """Drop the workspace, retaining the kernel tables."""
        self.workspace = None
