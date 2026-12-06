"""Friends-of-friends halo finder on the GPU.

find_fof:  positions[3, n] float32 (Mpc/h, box-periodic)
           -> FofCatalog: members grouped by halo + per-halo spans

Linking length ``ll = b (box^3 / n)^(1/3)`` with the standard b = 0.2.
Particles are binned on a uniform grid whose cell is at least one
linking length wide, so a 3^3 neighbourhood covers every candidate
pair; connected components come from a lock-free union-find (read-only
root walks while links race, then a separate compression pass;
``atomicCAS`` hooks the larger root onto the smaller).  Groups below
``min_np`` members are
dropped from the catalog.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np

b = 0.2         # linking length in mean interparticle spacings
min_np = 20     # smallest catalogued group


@dataclass
class FofCatalog:
    members: cp.ndarray         # particle indices grouped by halo
    offsets: cp.ndarray         # halo h spans members[offsets[h]:offsets[h+1]]
    particle_count: cp.ndarray  # int32 per halo

    @property
    def n(self):
        return self.particle_count.size


def find_fof(positions, box):
    """FoF catalog of ``positions[3, n]`` in a periodic ``box`` (Mpc/h)."""
    n = positions.shape[1]
    ll = b * box / n ** (1.0 / 3.0)
    # Cell width >= ll and at most ~one particle per cell.
    ncell = min(int(box / ll), int(n ** (1.0 / 3.0) + 0.5))

    u = positions * np.float32(ncell / box)
    cell = u.astype(cp.int32) % ncell
    cid = (cell[2] * ncell + cell[1]) * ncell + cell[0]
    order = cp.argsort(cid).astype(cp.int32, copy=False)
    counts = cp.bincount(cid, minlength=ncell ** 3)
    offsets = cp.zeros(ncell ** 3 + 1, dtype=cp.int32)
    cp.cumsum(counts, dtype=cp.int32, out=offsets[1:])

    label = cp.arange(n, dtype=cp.int32)
    blocks = ((n + 255) // 256,)
    link_kernel(
        blocks, (256,),
        (positions[0], positions[1], positions[2],
         order, offsets, label,
         np.float32(ll * ll), np.float32(box),
         np.int32(ncell), np.int32(n)))
    compress_kernel(blocks, (256,), (label, np.int32(n)))

    hid = cp.unique(label, return_inverse=True)[1]
    count = cp.bincount(hid)
    keep = count >= min_np

    grouped = keep[hid]
    horder = cp.argsort(cp.where(grouped, hid, n))
    members = horder[:int(grouped.sum())].astype(cp.int32, copy=False)
    particle_count = count[keep].astype(cp.int32, copy=False)
    halo_offsets = cp.zeros(particle_count.size + 1, dtype=cp.int32)
    cp.cumsum(particle_count, dtype=cp.int32, out=halo_offsets[1:])
    return FofCatalog(
        members=members,
        offsets=halo_offsets,
        particle_count=particle_count,
    )


CUDA = r'''
__device__ int find_root(const int* label, int i)
{
    while (label[i] != i) i = label[i];
    return i;
}

__device__ void unite(int* label, int a, int c)
{
    while (1) {
        int ra = find_root(label, a);
        int rc = find_root(label, c);
        if (ra == rc) return;
        if (ra < rc) { int t = ra; ra = rc; rc = t; }
        int prev = atomicCAS(&label[ra], ra, rc);
        if (prev == ra) return;
    }
}

extern "C" __global__
void link(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const int* __restrict__ order,
    const int* __restrict__ offsets,
    int* label,
    float ll2, float box, int ncell, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float xp = x[p];
    float yp = y[p];
    float zp = z[p];
    float scale = (float)ncell / box;
    int ci = ((int)(xp * scale)) % ncell;
    int cj = ((int)(yp * scale)) % ncell;
    int ck = ((int)(zp * scale)) % ncell;

    for (int oz = -1; oz <= 1; oz++) {
        int kk = (ck + oz + ncell) % ncell;
        for (int oy = -1; oy <= 1; oy++) {
            int jj = (cj + oy + ncell) % ncell;
            for (int ox = -1; ox <= 1; ox++) {
                int ii = (ci + ox + ncell) % ncell;
                int cid = (kk * ncell + jj) * ncell + ii;
                for (int j = offsets[cid]; j < offsets[cid + 1]; j++) {
                    int s = order[j];
                    if (s <= p) continue;      /* each pair once */
                    float dx = x[s] - xp;
                    float dy = y[s] - yp;
                    float dz = z[s] - zp;
                    dx -= box * rintf(dx / box);
                    dy -= box * rintf(dy / box);
                    dz -= box * rintf(dz / box);
                    if (dx * dx + dy * dy + dz * dz < ll2)
                        unite(label, p, s);
                }
            }
        }
    }
}

extern "C" __global__
void compress(int* label, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) label[p] = find_root(label, p);
}
'''

module = cp.RawModule(code=CUDA)
link_kernel = module.get_function("link")
compress_kernel = module.get_function("compress")
