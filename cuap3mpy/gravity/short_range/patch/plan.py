"""Patch planning: greedy cubes centered on density peaks (AP3M style).

TWO conditions have to hold, and missing the second one is easy.  A
cell must be dense -- ``dense_cells``, occupancy times its 5^3
neighbourhood against what a uniform region at ``patch_trigger_rho``
times mean density would score -- and then the dense cells must be
EXTENSIVE enough that a cube of them is worth an FFT: ``candidates``
requires the marked fill inside a cube to clear ``worth``, which at
size 4 means sixteen marked cells.

So a point-like knot triggers nothing however dense it is.  Building a
test configuration by making clumps tighter therefore moves AWAY from
triggering, not towards it: at fixed particle count a tighter clump
marks fewer cells.  What triggers is a broad overdensity -- a real
halo, or synthetically a cuspy profile rather than a Gaussian blob.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np

q = 8                                 # fine cells per root cell
pad = 2                               # halo root cells per side
sizes = (4, 8, 16)                    # patch edge, in root cells
worth = {4: 0.25, 8: 0.15, 16: 0.10}  # marked fraction worth an FFT


@dataclass
class PatchPlan:
    origins: dict               # size -> (n, 3) int32, zyx order
    covered: cp.ndarray         # flat (N**3,) uint8

    @property
    def n(self):
        out = 0
        for s in sizes:
            out += self.origins[s].shape[0]
        return out


def build_plan(cells, trigger):
    """Cell list -> patch plan: mark the dense cells, then cover them
    greedily with peak-centered cubes, largest worthwhile size first."""
    marked = dense_cells(cells, trigger)
    N = marked.shape[0]
    covered = cp.zeros((N, N, N), dtype=cp.uint8)
    taken = {s: [] for s in sizes}
    while True:
        rest = (marked & (covered == 0)).astype(cp.int32)
        origins, size = candidates(rest)
        if size.size == 0:
            break
        won = claim(origins, size, covered)
        if not won.any():
            break
        for s in sizes:
            hit = origins[won & (size == s)]
            if hit.shape[0]:
                taken[s].append(hit)

    origins = {}
    for s in sizes:
        if taken[s]:
            o = cp.concatenate(taken[s], axis=0)
            order = cp.lexsort(cp.stack((o[:, 2], o[:, 1], o[:, 0])))
            origins[s] = o[order]
        else:
            origins[s] = cp.empty((0, 3), dtype=cp.int32)
    return PatchPlan(origins, covered.reshape(-1))


def dense_cells(cells, trigger):
    """Dense root cells: occupancy times its 5^3 neighborhood sum, cut
    at the score of a uniform region at ``trigger`` x mean density."""
    N = cells.N
    counts = (
        cells.offsets[1:].astype(cp.int32, copy=False)
        - cells.offsets[:-1].astype(cp.int32, copy=False))
    grid = counts.reshape(N, N, N)
    score = grid.astype(cp.float32) * box_sum(grid, 5).astype(cp.float32)
    rho = trigger * cells.n / N ** 3
    return score >= np.float32(rho * (125.0 * rho))


def candidates(rest):
    """Candidate cubes: on every density peak (3^3 periodic local max),
    the largest size whose fill clears the ``worth`` bar; sorted
    big-first."""
    dens = box_sum(rest, 3)
    N = rest.shape[0]
    top = cp.empty((N, N, N), dtype=cp.bool_)
    threads = (32, 4, 2)
    blocks = ((N + 31) // 32, (N + 3) // 4, (N + 1) // 2)
    peaks_kernel(blocks, threads, (rest, dens, top, np.int32(N)))
    pk = cp.argwhere(top).astype(cp.int32)

    npk = pk.shape[0]
    size = cp.zeros(npk, dtype=cp.int32)
    f = cp.zeros(npk, dtype=cp.int32)
    for s in sizes:                      # ascending: the largest wins
        fs = box_sum(rest, s)[pk[:, 0], pk[:, 1], pk[:, 2]]
        ok = fs >= worth[s] * s ** 3
        size = cp.where(ok, np.int32(s), size)
        f = cp.where(ok, fs, f)
    keep = size > 0
    pk = pk[keep]
    size = size[keep]
    f = f[keep]

    origins = (pk - (size // 2)[:, None] + 1) % rest.shape[0]
    order = cp.lexsort(cp.stack(
        (-f.astype(cp.float64), -size.astype(cp.float64))))
    return origins[order], size[order]


def claim(origins, size, covered):
    """Sequential greedy accept while cubes stay disjoint (two patches
    covering one pair would count it twice); paints ``covered``.  One
    block: candidates stay strictly ordered, the s^3 scan of each is
    shared by the block's threads."""
    won = cp.empty(size.size, dtype=cp.uint8)
    claim_kernel(
        (1,), (256,),
        (origins, size, won, covered,
         np.int32(size.size), np.int32(covered.shape[0])))
    return won.astype(cp.bool_, copy=False)


def box_sum(field, s):
    """Periodic s^3 box sum; the cube counted at c has origin
    c - (s-1)//2 per axis: centred for odd s, one more cell on the
    high side for even s (= c - s//2 + 1, the patch origin rule).

    Separable: one pass per axis, each cell summing the s values of its
    window along that axis (``line_sum``).  Integer sums, order-free."""
    N = field.shape[0]
    out = field
    for axis in range(3):
        acc = cp.empty_like(out)
        stride = (N * N, N, 1)[axis]
        launch(line_sum_kernel, N ** 3, (
            out, acc, np.int32(N), np.int32(s), np.int32(stride),
            np.int32(axis)))
        out = acc
    return out


def launch(kernel, n, args):
    kernel(((n + 255) // 256,), (256,), args)


CUDA = r'''
/* Periodic window sum along one axis: out[c] = sum of the s values
   at coordinates c - (s-1)/2 ... c + s/2 (mod N) along `axis`. */
extern "C" __global__
void line_sum(
    const int* __restrict__ field,
    int* __restrict__ out,
    int N, int s, int stride, int axis)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n3 = (long long)N * N * N;
    if (id >= n3) return;
    int coord;
    if (axis == 0) coord = (int)(id / ((long long)N * N));
    else if (axis == 1) coord = (int)((id / N) % N);
    else coord = (int)(id % N);
    long long base = id - (long long)coord * stride;
    int c0 = coord - (s - 1) / 2;
    int acc = 0;
    for (int j = 0; j < s; j++) {
        int c = c0 + j;
        if (c < 0) c += N;
        if (c >= N) c -= N;
        acc += field[base + (long long)c * stride];
    }
    out[id] = acc;
}

/* Density peaks: a marked cell whose 3^3 box sum is >= that of each of
   its 26 periodic neighbours (ties count as peaks). */
extern "C" __global__
void peaks(
    const int* __restrict__ rest,
    const int* __restrict__ dens,
    bool* __restrict__ top,
    int N)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;
    if (ix >= N || iy >= N || iz >= N) return;
    long long id = ((long long)iz * N + iy) * N + ix;
    bool on = rest[id] > 0;
    int d = dens[id];
    for (int dz = -1; dz <= 1 && on; dz++) {
        int z = iz + dz; if (z < 0) z += N; if (z >= N) z -= N;
        for (int dy = -1; dy <= 1 && on; dy++) {
            int y = iy + dy; if (y < 0) y += N; if (y >= N) y -= N;
            for (int dx = -1; dx <= 1; dx++) {
                if (dz == 0 && dy == 0 && dx == 0) continue;
                int x = ix + dx; if (x < 0) x += N; if (x >= N) x -= N;
                if (d < dens[((long long)z * N + y) * N + x]) {
                    on = false;
                    break;
                }
            }
        }
    }
    top[id] = on;
}

/* One block; candidates processed strictly in order (the greedy
   semantics), each candidate's s^3 scan shared by the threads. */
extern "C" __global__
void claim(
    const int* __restrict__ origins,
    const int* __restrict__ size,
    unsigned char* __restrict__ won,
    unsigned char* __restrict__ covered,
    int ncand, int N)
{
    if (blockIdx.x != 0) return;
    __shared__ int hit;
    for (int c = 0; c < ncand; c++) {
        int s = size[c];
        int oz = origins[3 * c];
        int oy = origins[3 * c + 1];
        int ox = origins[3 * c + 2];
        int cube = s * s * s;
        if (threadIdx.x == 0) hit = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < cube; i += blockDim.x) {
            int iz = oz + i / (s * s); if (iz >= N) iz -= N;
            int iy = oy + (i / s) % s; if (iy >= N) iy -= N;
            int ix = ox + i % s;       if (ix >= N) ix -= N;
            if (covered[((long long)iz * N + iy) * N + ix]) hit = 1;
        }
        __syncthreads();
        int free = !hit;
        if (threadIdx.x == 0) won[c] = free;
        if (free) {
            for (int i = threadIdx.x; i < cube; i += blockDim.x) {
                int iz = oz + i / (s * s); if (iz >= N) iz -= N;
                int iy = oy + (i / s) % s; if (iy >= N) iy -= N;
                int ix = ox + i % s;       if (ix >= N) ix -= N;
                covered[((long long)iz * N + iy) * N + ix] = 1;
            }
        }
        __syncthreads();
    }
}
'''

module = cp.RawModule(code=CUDA)
line_sum_kernel = module.get_function("line_sum")
peaks_kernel = module.get_function("peaks")
claim_kernel = module.get_function("claim")
