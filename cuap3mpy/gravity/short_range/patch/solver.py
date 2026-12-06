"""The patch spectral solve: child potential S rho, parent S_1 (c rho).

One call = one batch of equal-size patches: deposit on the fine mesh,
rFFT, the child potential S rho per mode and the parent potential S_1
of the folded density on the root lattice (exactly what root PM saw of
these sources), one iFFT per interlace branch on each mesh, and one
gather that differences both by BCC18 and kicks the child force minus
the parent's — so what root PM already gave cancels at the particles.
S, S_1, c come prebuilt in a PatchPotential (kernel.py); deposit and
gather live in the shared ``..mesh``; ``PatchSolver`` owns the kernels
and the workspace and applies a given plan — planning is the caller's
job.
"""

import cupy as cp
import numpy as np

from ....core.dither import PATCH
from ..mesh import deposit, gather_kick_bcc18
from .kernel import load_kernel
from .plan import pad, q, sizes

# Blocks per FFT chunk, by box (patch and core kernels alike).
chunk = {64: 32, 96: 8, 160: 2}


class PatchSolver:
    """The patch runtime: prebuilt patch kernels plus the deposit
    workspace; ``kick`` applies one plan's patches to the particles."""

    def __init__(self, cfg):
        self.cfg = cfg
        # Patch/core batches come in many sizes, and rebuilding a cuFFT
        # plan per batch cost ~80 ms: they FFT in fixed chunks with the
        # plans cached (the cache is global).  Measured at z~0, s/node:
        # resident L100 N512 1.22 -> 0.88; streaming L100 N512
        # 3.53 -> 1.57, N1008 L500 11.18 -> 9.76, GPU peak not raised.
        cp.fft.config.get_plan_cache().set_size(64)
        cp.fft.config.get_plan_cache().set_memsize(1 << 30)
        self.kernels = {}
        for size in sizes:
            self.kernels[size] = load_kernel(size)
        self.workspace = None

    def kick(self, plan, cells, vel, scale, dt):
        """Kick every patch of ``plan``, largest size first."""
        if self.workspace is None:
            # Deposit workspace: patch_batch smallest boxes; larger
            # boxes just batch proportionally fewer.
            n0 = (sizes[0] + 2 * pad) * q
            self.workspace = cp.empty(
                (self.cfg.patch_batch, 2, n0, n0, n0), dtype=cp.float32)
        for size in sizes[::-1]:
            kernel = self.kernels[size]
            origins = plan.origins[size]
            step = max(1, self.workspace.size // (2 * kernel.box ** 3))
            for start in range(0, origins.shape[0], step):
                batch_kick(
                    kernel, cells, plan.covered,
                    origins[start:start + step], vel, scale, dt,
                    self.workspace)

    def free(self):
        """Drop the workspace, retaining the kernels."""
        self.workspace = None


def batch_kick(kernel, cells, covered, origins, vel, scale, dt, workspace):
    """Kick one batch of equal-size patches into ``vel``."""
    nb = origins.shape[0]
    box = kernel.box
    rho = workspace.reshape(-1)[:nb * 2 * box ** 3].reshape(
        nb, 2, box, box, box)
    rho.fill(0.0)
    deposit(cells, covered, origins, rho, q, q * pad, 1)
    phi, phi1 = potential(rho, kernel)
    gather_kick_bcc18(
        cells, covered, origins, phi, phi1, vel, scale, dt, q, q * pad,
        kernel.ratio, PATCH)


def potential(rho, kernel):
    """The child potential of a deposited batch, written over ``rho``,
    and the parent potential (nb, 2, bh, bh, bh).

    ``chunk[box]`` blocks per transform, the tail zero-padded, so cuFFT
    sees one shape per box and cached plans are reused (the fold and the
    mix act block by block, so chunking does not change the result);
    each chunk's density is consumed by its rFFT before the potential
    lands in its place."""
    nb = rho.shape[0]
    bh = kernel.box // kernel.ratio
    phi1 = cp.empty((nb, 2, bh, bh, bh), dtype=cp.float32)
    c = chunk[kernel.box]
    for s in range(0, nb, c):
        m = min(c, nb - s)
        sub = rho[s:s + c]
        if m < c:
            sub = cp.zeros((c,) + rho.shape[1:], dtype=rho.dtype)
            sub[:m] = rho[s:s + m]
        child, parent = level_potentials(sub, kernel)
        rho[s:s + m] = child[:m]
        phi1[s:s + m] = parent[:m]
        del sub, child, parent
    return rho, phi1


def level_potentials(rho, kernel):
    """rFFT; child potential in place, one fine iFFT per branch; the
    fold's root-lattice deposit times S_1, one root-sized iFFT per
    branch.  Child forward-normalised (the gather divides by box^3),
    parent unnormalised-inverse (a plain field)."""
    nb = rho.shape[0]
    box = kernel.box
    half = box // 2 + 1
    rhohat = cp.fft.rfftn(rho, axes=(-3, -2, -1))
    hhat0, hhat1 = fold(rhohat, kernel)
    threads = (32, 4, 2)
    blocks = ((half + 31) // 32, (box + 3) // 4, (nb * box + 1) // 2)
    potential_kernel(
        blocks, threads,
        (rhohat, kernel.S, np.int32(nb), np.int32(box), np.int32(half)))
    child = cp.fft.irfftn(
        rhohat, s=(box, box, box), axes=(-3, -2, -1), norm="forward")
    del rhohat
    bh = box // kernel.ratio
    h0 = hhat0[..., :bh // 2 + 1]
    h1 = hhat1[..., :bh // 2 + 1]
    S1 = kernel.S1
    parenthat = cp.stack((0.5 * (S1[0] * h0 + S1[2] * h1),
                          0.5 * (S1[1] * h0 + S1[0] * h1)), axis=1)
    parent = cp.fft.irfftn(parenthat, s=(bh, bh, bh), axes=(-3, -2, -1))
    return child, parent


def fold(rhohat, kernel):
    """Weighted alias sum of branch 1 onto both parent sublattices."""
    nb = rhohat.shape[0]
    bh = kernel.box // kernel.ratio
    hhat0 = cp.empty((nb, bh, bh, bh), dtype=cp.complex64)
    hhat1 = cp.empty_like(hhat0)
    threads = (8, 4, 4)
    blocks = ((bh + 7) // 8, (bh + 3) // 4, (nb * bh + 3) // 4)
    fold_kernel(
        blocks, threads,
        (rhohat, kernel.c0, kernel.c1, hhat0, hhat1,
         np.int32(nb), np.int32(kernel.box),
         np.int32(kernel.box // 2 + 1), np.int32(bh),
         np.int32(kernel.ratio)))
    return hhat0, hhat1


CUDA = r'''
#include <cuComplex.h>

extern "C" {

/* Branch-1 spectrum at full-cube index (iz, iy, ix), reading the rFFT
   half-box and its conjugate mirror. */
__device__ __forceinline__ cuFloatComplex rho1_mode(
    const cuFloatComplex* __restrict__ rho_hat,
    int b, int iz, int iy, int ix, int box, int half)
{
    long long fine3 = (long long)box * box * half;
    long long base = ((long long)b * 2 + 1) * fine3;
    if (ix < half) {
        return rho_hat[base + ((long long)iz * box + iy) * half + ix];
    }
    int mz = iz == 0 ? 0 : box - iz;
    int my = iy == 0 ? 0 : box - iy;
    int mx = box - ix;
    return cuConjf(rho_hat[base + ((long long)mz * box + my) * half + mx]);
}

__global__ void fold(
    const cuFloatComplex* __restrict__ rho_hat,
    const cuFloatComplex* __restrict__ c0,
    const cuFloatComplex* __restrict__ c1,
    cuFloatComplex* __restrict__ rho_h0,
    cuFloatComplex* __restrict__ rho_h1,
    int nb, int box, int half, int bh, int ratio)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int pz = blockIdx.z * blockDim.z + threadIdx.z;
    if (ix >= bh || iy >= bh || pz >= nb * bh) return;
    int b = pz / bh;
    int iz = pz - b * bh;

    cuFloatComplex h0 = make_cuFloatComplex(0.0f, 0.0f);
    cuFloatComplex h1 = make_cuFloatComplex(0.0f, 0.0f);
    for (int az = 0; az < ratio; az++) {
        int fz = iz + az * bh;
        for (int ay = 0; ay < ratio; ay++) {
            int fy = iy + ay * bh;
            for (int ax = 0; ax < ratio; ax++) {
                int fx = ix + ax * bh;
                cuFloatComplex v = rho1_mode(
                    rho_hat, b, fz, fy, fx, box, half);
                cuFloatComplex t0 = cuCmulf(v, c0[fx]);
                t0 = cuCmulf(t0, c0[fy]);
                t0 = cuCmulf(t0, c0[fz]);
                h0 = cuCaddf(h0, t0);
                cuFloatComplex t1 = cuCmulf(v, c1[fx]);
                t1 = cuCmulf(t1, c1[fy]);
                t1 = cuCmulf(t1, c1[fz]);
                h1 = cuCaddf(h1, t1);
            }
        }
    }
    long long id = (long long)b * bh * bh * bh
        + ((long long)iz * bh + iy) * bh + ix;
    float norm = (float)(ratio * ratio * ratio);
    rho_h0[id] = make_cuFloatComplex(h0.x / norm, h0.y / norm);
    rho_h1[id] = make_cuFloatComplex(h1.x / norm, h1.y / norm);
}

/* One mode of the child potential, in place on rho_hat:
   P0 = (S_s rho0 + S_m rho1)/2,  P1 = (S_p rho0 + S_s rho1)/2;
   S: (3 ch, fine), channels 0 = same, 1 = plus, 2 = minus. */
__global__ void potential(
    cuFloatComplex* rho_hat,
    const cuFloatComplex* __restrict__ S,
    int nb, int box, int half)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int pz = blockIdx.z * blockDim.z + threadIdx.z;
    if (ix >= half || iy >= box || pz >= nb * box) return;
    int b = pz / box;
    int iz = pz - b * box;
    long long fine3 = (long long)box * box * half;
    long long fine = ((long long)iz * box + iy) * half + ix;
    long long id0 = (long long)b * 2 * fine3 + fine;
    long long id1 = id0 + fine3;

    cuFloatComplex rho0 = rho_hat[id0];
    cuFloatComplex rho1 = rho_hat[id1];
    cuFloatComplex Ss = S[fine];
    cuFloatComplex Sp = S[fine3 + fine];
    cuFloatComplex Sm = S[2 * fine3 + fine];
    cuFloatComplex P0 = cuCaddf(cuCmulf(Ss, rho0), cuCmulf(Sm, rho1));
    cuFloatComplex P1 = cuCaddf(cuCmulf(Sp, rho0), cuCmulf(Ss, rho1));
    P0 = make_cuFloatComplex(0.5f * P0.x, 0.5f * P0.y);
    P1 = make_cuFloatComplex(0.5f * P1.x, 0.5f * P1.y);
    rho_hat[id0] = P0;
    rho_hat[id1] = P1;
}

}  /* extern "C" */
'''

module = cp.RawModule(code=CUDA)
fold_kernel = module.get_function("fold")
potential_kernel = module.get_function("potential")
