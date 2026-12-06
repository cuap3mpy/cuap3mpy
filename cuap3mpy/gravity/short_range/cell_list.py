"""GPU cell list over root cells for short-range particle pairs.

Input is the fixed-point position tuple ALREADY sorted by cell id
(``Particles.sort_by_cell`` runs before every force evaluation), so the
storage order IS the cell order -- no permutation array is needed.
One gather pass reads the packed coordinates and splits each into its
two halves: the top bits, counted from ``P.corner``, become ``cid``
(flattened cell index on the ``ncell`` cells of the list, transient --
nothing per-particle persists beyond the positions) and feed the
occupancy histogram, the low bits become ``pos4[:, :3]``, the
cell-local fractional coordinates in ``[0, 1)`` as float32 (float4
rows for one vectorized load per particle).
``offsets[c] : offsets[c+1]`` spans cell ``c``'s particles.
"""

from dataclasses import dataclass
import math

import cupy as cp
import numpy as np


@dataclass
class SortedCellList:
    pos4: cp.ndarray
    cid: cp.ndarray
    offsets: cp.ndarray
    N: int

    @property
    def n(self):
        return self.cid.size


@dataclass
class SortedSubcellList:
    pos4: cp.ndarray
    pid: cp.ndarray
    cid: cp.ndarray
    offsets: cp.ndarray
    rootmap: cp.ndarray
    m: int

    @property
    def n(self):
        return self.pid.size


def build_cell_list(P, ncell):
    """Cell-local coordinates and spans on ``ncell`` cells per side."""
    n = P.n
    cid = cp.empty(n, dtype=cp.int32)
    pos4 = cp.empty((n, 4), dtype=cp.float32)
    counts = cp.zeros(ncell ** 3, dtype=cp.int32)
    threads = 256
    gather_cells(
        ((n + threads - 1) // threads,), (threads,),
        (P.pos[0], P.pos[1], P.pos[2], pos4, cid, counts,
         np.int32(P.cfg.N), np.int32(P.corner[0]),
         np.int32(P.corner[1]), np.int32(P.corner[2]),
         np.int32(ncell), np.int32(n)),
    )

    offsets = cp.empty(ncell ** 3 + 1, dtype=cp.int32)
    offsets[0] = 0
    cp.cumsum(counts, dtype=cp.int32, out=offsets[1:])

    return SortedCellList(
        pos4=pos4,
        cid=cid,
        offsets=offsets,
        N=ncell,
    )


def build_subcell_list(cells, roots, rcut_dx):
    """Sparse subcells no narrower than the requested cutoff."""
    m = math.floor(1.0 / rcut_dx)
    rootmap = cp.full(cells.N ** 3, -1, dtype=cp.int32)
    rootmap[roots] = cp.arange(roots.size, dtype=cp.int32)

    owner = rootmap[cells.cid]
    pid = cp.nonzero(owner >= 0)[0].astype(cp.int32, copy=False)
    pos4 = cells.pos4[pid]
    owner = owner[pid]
    ix = cp.minimum((pos4[:, 0] * m).astype(cp.int32), m - 1)
    iy = cp.minimum((pos4[:, 1] * m).astype(cp.int32), m - 1)
    iz = cp.minimum((pos4[:, 2] * m).astype(cp.int32), m - 1)
    bid = ((owner * m + iz) * m + iy) * m + ix
    order = cp.argsort(bid)
    bid = bid[order]
    pid = pid[order]
    pos4 = pos4[order]
    cid = cells.cid[pid]

    counts = cp.bincount(bid, minlength=roots.size * m ** 3)
    offsets = cp.empty(counts.size + 1, dtype=cp.int32)
    offsets[0] = 0
    cp.cumsum(counts, dtype=cp.int32, out=offsets[1:])
    return SortedSubcellList(
        pos4=pos4,
        pid=pid,
        cid=cid,
        offsets=offsets,
        rootmap=rootmap,
        m=m,
    )


CUDA = r'''
extern "C" __global__
void gather_cells(
    const unsigned int* qx,
    const unsigned int* qy,
    const unsigned int* qz,
    float4* pos4,
    int* cid,
    int* counts,
    int N, int cx0, int cy0, int cz0, int nc, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;

    /* Bin-center position in cells is (2q + 1) N / 2^33: the 64-bit
       product splits exactly into cell index (bits 33+) and in-cell
       fraction (low 33 bits) for any N.  The cell is counted from
       the corner, wrapped; the fraction is clamped one float32 ulp
       below 1 so a remainder within 2^-25 of the edge cannot round
       onto the next cell. */
    unsigned long long tx = (2ull * qx[p] + 1ull) * (unsigned long long)N;
    unsigned long long ty = (2ull * qy[p] + 1ull) * (unsigned long long)N;
    unsigned long long tz = (2ull * qz[p] + 1ull) * (unsigned long long)N;
    unsigned int cx = ((unsigned int)(tx >> 33) + (unsigned int)(N - cx0))
                      % (unsigned int)N;
    unsigned int cy = ((unsigned int)(ty >> 33) + (unsigned int)(N - cy0))
                      % (unsigned int)N;
    unsigned int cz = ((unsigned int)(tz >> 33) + (unsigned int)(N - cz0))
                      % (unsigned int)N;
    int c = (int)((cz * (unsigned int)nc + cy) * (unsigned int)nc + cx);
    cid[p] = c;
    atomicAdd(&counts[c], 1);

    unsigned long long mask = (1ull << 33) - 1ull;
    double inv = 1.0 / 8589934592.0;
    float4 u;
    u.x = fminf((float)((double)(tx & mask) * inv), 0.99999994f);
    u.y = fminf((float)((double)(ty & mask) * inv), 0.99999994f);
    u.z = fminf((float)((double)(tz & mask) * inv), 0.99999994f);
    u.w = 0.0f;
    pos4[p] = u;
}
'''

module = cp.RawModule(code=CUDA)
gather_cells = module.get_function("gather_cells")
