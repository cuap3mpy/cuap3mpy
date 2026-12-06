"""Memory-bounded FoF backend for host-resident positions.

Positions are one ``(3, npart)`` float32 host array in Mpc/h (NumPy or
mmap); only one slab of it is on the GPU at a time.  A slab contains
whole particle-grid cells plus one linking-length ghost layer on its right.
The union of the slab graphs is therefore the exact periodic FoF graph with
``b = 0.2``; only its construction order differs from ``halos.fof``.

After the global components are known, member positions are grouped on the
GPU and measured in batches with the same shrinking-sphere, M200c, Vmax and
``1, 2, 4, 8 eps`` definitions as ``halos.HaloCatalog``.
"""

import time

import cupy as cp
import numpy as np

from .catalog import HaloProperties


b = 0.2
fof_min_np = 20
chunk_size = 1 << 24


def particle_cells(x, N, box):
    """Particle x-cell indices on the N-cell lattice."""
    cell = (x * np.float32(N / box)).astype(np.int32)
    np.minimum(cell, N - 1, out=cell)
    return cell


def slab_masks(x, x0, x1, N, box, ll):
    """Core and right-ghost masks for one lattice-aligned slab."""
    cell = particle_cells(x, N, box)
    core = (cell >= x0) & (cell < x1)
    if x1 < N:
        ghost = (cell == x1) & (x < np.float32(x1 * box / N + ll))
    else:
        ghost = (cell == 0) & (x < np.float32(ll))
    return core, ghost


def copy_selected(pos, mask, p0, p1, xyz, gid, q0):
    """Copy one mask from a position chunk into a slab array."""
    local = np.flatnonzero(mask)
    q1 = q0 + local.size
    for c in range(3):
        xyz[c, q0:q1] = pos[c, p0:p1][local]
    gid[q0:q1] = local.astype(np.int32) + np.int32(p0)
    return q1


def batch_end(offsets, h0, max_members):
    """Largest halo batch whose member span does not exceed the target."""
    h1 = int(np.searchsorted(
        offsets, offsets[h0] + max_members, side="right"
    )) - 1
    return max(h0 + 1, min(h1, offsets.size - 1))


class SlabHaloCatalog:
    """Exact slab FoF followed by memory-bounded halo measurement."""

    def __init__(self, pos, box, mp, eps, slab_cells, batch_members):
        self.pos = pos
        self.npart = self.pos.shape[1]
        self.N = round(self.npart ** (1.0 / 3.0))
        self.box = box
        self.mp = mp
        self.eps = eps
        self.slab_cells = slab_cells
        self.batch_members = batch_members
        self.ll = b * box / self.N

    def count_slab(self, x0, x1):
        """Count core and right-ghost particles without loading y and z."""
        ncore = 0
        nghost = 0
        for p0 in range(0, self.npart, chunk_size):
            p1 = min(p0 + chunk_size, self.npart)
            x = np.asarray(self.pos[0, p0:p1])
            core, ghost = slab_masks(
                x, x0, x1, self.N, self.box, self.ll)
            ncore += int(core.sum())
            nghost += int(ghost.sum())
        return ncore, nghost

    def load_slab(self, x0, x1):
        """Load core particles first and right ghosts second."""
        ncore, nghost = self.count_slab(x0, x1)
        xyz = np.empty((3, ncore + nghost), dtype=np.float32)
        gid = np.empty(ncore + nghost, dtype=np.int32)
        qcore = 0
        qghost = ncore
        for p0 in range(0, self.npart, chunk_size):
            p1 = min(p0 + chunk_size, self.npart)
            x = np.asarray(self.pos[0, p0:p1])
            core, ghost = slab_masks(
                x, x0, x1, self.N, self.box, self.ll)
            qcore = copy_selected(
                self.pos, core, p0, p1, xyz, gid, qcore)
            qghost = copy_selected(
                self.pos, ghost, p0, p1, xyz, gid, qghost)
        assert qcore == ncore
        assert qghost == ncore + nghost
        return xyz, gid, ncore

    def link_slab(self, global_label, host_xyz, host_gid, ncore, x0, nx):
        """Union one core+right-ghost slab into the global FoF labels."""
        xyz = cp.asarray(host_xyz)
        gid = cp.asarray(host_gid)
        nlocal = gid.size
        scale = np.float32(self.N / self.box)
        cx = (xyz[0] * scale).astype(cp.int32) % self.N
        cy = (xyz[1] * scale).astype(cp.int32) % self.N
        cz = (xyz[2] * scale).astype(cp.int32) % self.N
        cx = (cx - x0 + self.N) % self.N
        nxlocal = nx + 1
        cid = (cz * self.N + cy) * nxlocal + cx
        order = cp.argsort(cid).astype(cp.int32, copy=False)
        counts64 = cp.bincount(cid, minlength=nxlocal * self.N**2)
        offsets = cp.zeros(nxlocal * self.N**2 + 1, dtype=cp.int32)
        cp.cumsum(counts64, dtype=cp.int32, out=offsets[1:])
        del counts64, cid, cx, cy, cz

        label = cp.arange(nlocal, dtype=cp.int32)
        blocks = ((ncore + 255) // 256,)
        slab_link_kernel(
            blocks, (256,),
            (xyz[0], xyz[1], xyz[2], order, offsets, label,
             np.float32(self.ll**2), np.float32(self.box),
             np.int32(self.N), np.int32(nxlocal), np.int32(x0),
             np.int32(ncore), np.int32(nlocal)))
        blocks = ((nlocal + 255) // 256,)
        compress_kernel(blocks, (256,), (label, np.int32(nlocal)))
        root_gid = gid[label]
        global_union_kernel(
            blocks, (256,),
            (global_label, gid, root_gid, np.int32(nlocal)))
        cp.cuda.Stream.null.synchronize()
        del xyz, gid, order, offsets, label, root_gid

    def find_components(self):
        """Global compressed labels for the exact slab-union FoF graph."""
        label = cp.arange(self.npart, dtype=cp.int32)
        nslab = (self.N + self.slab_cells - 1) // self.slab_cells
        for i in range(nslab):
            x0 = i * self.slab_cells
            x1 = min(x0 + self.slab_cells, self.N)
            t0 = time.perf_counter()
            xyz, gid, ncore = self.load_slab(x0, x1)
            self.link_slab(label, xyz, gid, ncore, x0, x1 - x0)
            print(
                f"[fof] slab {i + 1}/{nslab}, cells={x0}:{x1}, "
                f"core={ncore}, ghost={gid.size - ncore}, "
                f"time={time.perf_counter() - t0:.2f} s",
                flush=True)
            del xyz, gid
        blocks = ((self.npart + 255) // 256,)
        compress_kernel(blocks, (256,), (label, np.int32(self.npart)))
        cp.cuda.Stream.null.synchronize()
        return label

    def group_positions(self, label):
        """Group retained FoF-member positions contiguously on the GPU."""
        blocks = ((self.npart + 255) // 256,)
        root_count = cp.zeros(self.npart, dtype=cp.uint32)
        count_root_kernel(
            blocks, (256,), (label, root_count, np.int32(self.npart)))
        roots = cp.flatnonzero(root_count >= fof_min_np).astype(
            cp.int32, copy=False)
        particle_count = root_count[roots].astype(cp.int32)
        nh = particle_count.size
        offsets = cp.zeros(nh + 1, dtype=cp.int64)
        cp.cumsum(particle_count, dtype=cp.int64, out=offsets[1:])
        nmembers = int(offsets[-1])
        root_to_hid = cp.full(self.npart, -1, dtype=cp.int32)
        root_to_hid[roots] = cp.arange(nh, dtype=cp.int32)
        del roots, root_count

        grouped = cp.empty((3, nmembers), dtype=cp.float32)
        cursor = cp.zeros(nh, dtype=cp.uint32)
        for p0 in range(0, self.npart, chunk_size):
            p1 = min(p0 + chunk_size, self.npart)
            x = cp.asarray(self.pos[0, p0:p1])
            y = cp.asarray(self.pos[1, p0:p1])
            z = cp.asarray(self.pos[2, p0:p1])
            blocks = ((p1 - p0 + 255) // 256,)
            scatter_member_kernel(
                blocks, (256,),
                (label, root_to_hid, offsets, cursor,
                 x, y, z, grouped[0], grouped[1], grouped[2],
                 np.int32(p0), np.int32(p1 - p0)))
            del x, y, z
            if p0 == 0 or p1 == self.npart \
                    or p1 // chunk_size % 8 == 0:
                print(f"[group] {p1}/{self.npart}", flush=True)
        cp.cuda.Stream.null.synchronize()
        assert bool(cp.all(cursor == particle_count))
        count = cp.asnumpy(particle_count)
        offset = cp.asnumpy(offsets)
        del label, root_to_hid, cursor, particle_count, offsets
        print(
            f"[group] halos={nh}, retained particles={nmembers}",
            flush=True)
        return grouped, count, offset

    def measure_batch(self, grouped, count, offsets, h0, h1):
        """Measure one contiguous halo batch with HaloProperties."""
        p0 = int(offsets[h0])
        p1 = int(offsets[h1])
        positions = grouped[:, p0:p1]
        local_count = cp.asarray(count[h0:h1], dtype=cp.int32)
        local_offsets = cp.asarray(
            offsets[h0:h1 + 1] - p0, dtype=cp.int64)
        properties = HaloProperties(
            positions, local_count, local_offsets,
            self.box, self.mp, self.eps)
        result = {
            "mass": cp.asnumpy(properties.m200c),
            "vmax": cp.asnumpy(properties.vmax),
            "rvir": cp.asnumpy(properties.r200c),
            "np": count[h0:h1].copy(),
            "m_eps": cp.asnumpy(properties.aperture_mass[0]),
            "m_2eps": cp.asnumpy(properties.aperture_mass[1]),
            "m_4eps": cp.asnumpy(properties.aperture_mass[2]),
            "m_8eps": cp.asnumpy(properties.aperture_mass[3]),
            "x": cp.asnumpy(properties.center[0]),
            "y": cp.asnumpy(properties.center[1]),
            "z": cp.asnumpy(properties.center[2]),
            "valid": cp.asnumpy(properties.valid),
        }
        del positions, local_count, local_offsets, properties
        return result

    def measure_groups(self, grouped, count, offsets):
        """Measure all retained FoF groups in bounded halo batches."""
        names = (
            "mass", "vmax", "rvir", "np", "m_eps", "m_2eps",
            "m_4eps", "m_8eps", "x", "y", "z", "valid")
        result = {}
        for name in names:
            dtype = np.bool_ if name == "valid" else np.float64
            if name == "np":
                dtype = np.int32
            result[name] = np.empty(count.size, dtype=dtype)
        h0 = 0
        while h0 < count.size:
            h1 = batch_end(offsets, h0, self.batch_members)
            t0 = time.perf_counter()
            measured = self.measure_batch(grouped, count, offsets, h0, h1)
            for name in names:
                result[name][h0:h1] = measured[name]
            print(
                f"[measure] halos={h0}:{h1}/{count.size}, "
                f"members={offsets[h1] - offsets[h0]}, "
                f"time={time.perf_counter() - t0:.2f} s",
                flush=True)
            h0 = h1
        return result

    def measure(self):
        """Every FoF group of at least ``fof_min_np`` members, measured."""
        label = self.find_components()
        grouped, count, offsets = self.group_positions(label)
        result = self.measure_groups(grouped, count, offsets)
        del grouped
        return result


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
void slab_link(
    const float* x, const float* y, const float* z,
    const int* order, const int* offsets, int* label,
    float ll2, float box, int N, int nxlocal, int x0,
    int ncore, int nlocal)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= ncore) return;
    float scale = (float)N / box;
    int gx = ((int)(x[p] * scale)) % N;
    int cx = (gx - x0 + N) % N;
    int cy = ((int)(y[p] * scale)) % N;
    int cz = ((int)(z[p] * scale)) % N;

    for (int oz = -1; oz <= 1; oz++) {
        int kk = (cz + oz + N) % N;
        for (int oy = -1; oy <= 1; oy++) {
            int jj = (cy + oy + N) % N;
            for (int ox = -1; ox <= 1; ox++) {
                int ii = cx + ox;
                if (ii < 0 || ii >= nxlocal) continue;
                int cid = (kk * N + jj) * nxlocal + ii;
                for (int j = offsets[cid]; j < offsets[cid + 1]; j++) {
                    int s = order[j];
                    if (s <= p || s >= nlocal) continue;
                    float dx = x[s] - x[p];
                    float dy = y[s] - y[p];
                    float dz = z[s] - z[p];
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

extern "C" __global__
void global_union(int* label, const int* a, const int* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) unite(label, a[i], c[i]);
}

extern "C" __global__
void count_root(const int* label, unsigned int* count, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) atomicAdd(&count[label[p]], 1u);
}

extern "C" __global__
void scatter_member(
    const int* label, const int* root_to_hid,
    const long long* offsets, unsigned int* cursor,
    const float* x, const float* y, const float* z,
    float* gx, float* gy, float* gz, int p0, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = root_to_hid[label[p0 + i]];
    if (h < 0) return;
    unsigned int slot = atomicAdd(&cursor[h], 1u);
    long long q = offsets[h] + slot;
    gx[q] = x[i];
    gy[q] = y[i];
    gz[q] = z[i];
}
'''


module = cp.RawModule(code=CUDA)
slab_link_kernel = module.get_function("slab_link")
compress_kernel = module.get_function("compress")
global_union_kernel = module.get_function("global_union")
count_root_kernel = module.get_function("count_root")
scatter_member_kernel = module.get_function("scatter_member")
