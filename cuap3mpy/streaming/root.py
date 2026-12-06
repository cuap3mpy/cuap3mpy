"""Streaming root PM: the grids stay on the GPU, the particles flow past.

Same physics as ``forces.PMGravity`` at N/2 -- the BCC18 potential
solver, the two interlacing phases, the same deposit kernel -- only the
particle scheduling differs.  The two density grids are cleared once per
evaluation and every tile deposits its owned slice into them (the slice
held in a ``Particles`` of the root Config, so the same integers are
read on the N/2 mesh); ``solve`` then turns them into the two potential
grids and cuts each into the eight tile windows, kept on the host
(``blocks[t][phase]``, pinned: 8 x 2 x n^3 floats, 9.0 GB at N = 1008).
No particle passes through here: a tile reads its window with the N/2
BCC18 gather, minus its own root law (see ``tile_force``).

The root's fine lattice has N nodes per side at spacing dx, so tile
t's window is the ``n``-node cube starting at its frame's corner,
wrapped; the interlacing shifts agree because the cut sits on root
nodes.  The shared joint kernel factors stay resident on the device.
"""

from dataclasses import replace

import cupy as cp
import numpy as np

from ..core.pinned import pinned
from ..gravity.root_pm import PotentialSolver, allocate_grid, deposit_tsc
from ..gravity.root_pm.solver import launch3d


class RootPM:
    """Root BCC18 potential grids for host-resident particles, by tile
    window."""

    def __init__(self, cfg, tiles):
        self.cfg = replace(cfg, N=cfg.N // 2)
        self.tiles = tiles
        self.solver = PotentialSolver(self.cfg)
        self.rho = [None, None]
        nt = tiles.n
        self.blocks = []
        for t in range(8):
            self.blocks.append([pinned((nt, nt, nt), np.float32),
                                pinned((nt, nt, nt), np.float32)])
        # Two windows alternate between the gather kernel and the D2H
        # engine.  Allocate them only at the first solve: the N = 1008
        # IC already comes close to filling the card.
        self.window_buffers = [None, None]
        self.d2h = cp.cuda.Stream(non_blocking=True)

    def clear(self):
        """Fresh density grids for one evaluation."""
        for phase in range(2):
            self.rho[phase] = allocate_grid(self.cfg)

    def deposit(self, P):
        """Accumulate the TSC density of ``P`` (a ``Particles`` of the
        root Config) on both interlaced grids (``clear`` zeroes, this
        never does)."""
        for phase in range(2):
            deposit_tsc(P, self.rho[phase], phase)

    def solve(self, pf):
        """The two potential grids of the deposited density, cut into
        the tile windows ``blocks[t][phase]`` on the host."""
        spectra = []
        for phase in range(2):
            spectra.append(self.solver.density_hat(self.rho[phase]))
        phi = self.solver.potential(spectra[0], spectra[1], pf)
        compute = cp.cuda.get_current_stream()
        window_ready = [cp.cuda.Event(), cp.cuda.Event()]
        copy_done = [cp.cuda.Event(), cp.cuda.Event()]
        copied = [False, False]
        for phase in range(2):
            for t in range(8):
                i = t % 2
                if copied[i]:
                    compute.wait_event(copy_done[i])
                window = self.window(phi[phase], t, i)
                window_ready[i].record(compute)
                self.d2h.wait_event(window_ready[i])
                window.get(out=self.blocks[t][phase],
                           stream=self.d2h, blocking=False)
                copy_done[i].record(self.d2h)
                copied[i] = True
        self.d2h.synchronize()

    def window(self, field, t, i):
        """Tile t's cut of one root grid: (nt, nt, nt) from its
        corner, wrapped through the box (one gather kernel into window
        buffer i)."""
        nt = self.tiles.n
        n = 2 * self.cfg.N
        if self.window_buffers[i] is None:
            self.window_buffers[i] = cp.empty(
                (nt, nt, nt), dtype=cp.float32)
        out = self.window_buffers[i]
        corner = self.tiles.corner(t)
        launch3d(window_kernel, nt, nt, (
            field, out,
            np.int32(corner[0]), np.int32(corner[1]), np.int32(corner[2]),
            np.int32(n), np.int32(n + 2), np.int32(nt)))
        return out

    def free(self):
        """Drop grids, window buffers and FFT workspace."""
        self.d2h.synchronize()
        self.rho = [None, None]
        self.window_buffers = [None, None]
        self.solver.free()


CUDA = r"""
// One window node per thread: the root grid (n, n, n + 2 padded rows)
// read at the wrapped global index of window node (k, j, i).
extern "C" __global__ void window(
    const float* field, float* out, int x0, int y0, int z0,
    int n, int row, int nt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nt || j >= nt || k >= nt) return;
    int x = (x0 + i) % n;
    int y = (y0 + j) % n;
    int z = (z0 + k) % n;
    out[((long long)k * nt + j) * nt + i] =
        field[((long long)z * n + y) * row + x];
}
"""

module = cp.RawModule(code=CUDA)
window_kernel = module.get_function("window")
