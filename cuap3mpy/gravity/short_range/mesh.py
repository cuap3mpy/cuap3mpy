"""TSC deposit and gather-kick on the local stage meshes (patch, core).

A block of ``t^3`` root cells owns a local fine mesh of ``box = t q +
2 pad`` nodes per side.  The patch has ``q = 8, pad = 16``; the core
``q = 32, pad = q/2``.  A particle in block
cell c at cell fraction u sits at fine coordinate ``(c + u) q + pad``.
Both interlace branches (shifted half a fine cell) share one grid of
shape (batch, 2, box, box, box).

Deposit reads the mask-selected cells of the block plus its halo
neighbourhood.  ``wrap``: a patch is local-periodic (indices wrap at
the box faces); the core stage SKIPS any particle whose stencil would
leave the box — such a source is at least ``(pad - 2) / q`` = 0.4375 dx
from every gathered target.  That is inside the reach of the core
residual (its potential lives in r < 0.5 dx) and of the parent's
fluctuating part, so the drop is a small truncation, not exact.  Gather
kicks the mask-selected cells of the block interior, whose stencils
stay inside the box by construction.
"""

import cupy as cp
import numpy as np

from ...core.dither import stage_salt, source as dither_source
from ..root_pm.mesh import bcc18_source

null_ptr = np.uintp(0)


def deposit(cells, mask, origins, rho, q, pad, wrap):
    """Mask-selected TSC deposit of one batch of equal-size blocks."""
    nb = origins.shape[0]
    box = rho.shape[-1]
    t = (box - 2 * pad) // q
    nbr = t + 2 * ((pad + q - 1) // q)
    deposit_kernel(
        (nb * nbr ** 3,), (64,),
        (cells.pos4, cells.offsets, origins, mask, rho,
         np.int32(nb), np.int32(cells.N), np.int32(q), np.int32(pad),
         np.int32(t), np.int32(box), np.int32(wrap)))


def gather_kick_bcc18(cells, mask, origins, phi, phi1, vel, scale, dt, q,
                      pad, ratio, stage, time_code=None):
    """Interior-selected gather of the child BCC18 force of ``phi``
    (batch, 2, box, box, box) minus the parent's of ``phi1`` (batch, 2,
    bh, bh, bh), bh = box/ratio, kicked as ``scale * dt * F``.

    F = -(1/H) sum_v a_v sgn(v) Phi(x + v H/2) at both spacings, H = 1/q
    and ratio/q root cells.  ``phi`` is forward-normalised (hence the
    1/box^3), ``phi1`` a plain field.  The parent sublattice s holds
    the fold of fine branch 1 at fine offset 1 - ratio/(1+s), i.e. its
    node m sits at fine coordinate ratio (m + s/2) + ratio/2: parent
    coordinate f/ratio - 1/2, the child's interlace convention.  With
    ``time_code``, ``dt`` is the four target intervals; a zero interval
    skips that target."""
    nb = origins.shape[0]
    box = phi.shape[-1]
    t = (box - 2 * pad) // q
    if time_code is None:
        dts = (dt, dt, dt, dt)
        time_code = null_ptr
    else:
        dts = dt
    # Each mesh's two branches each carry the full deposit: halve.
    bcc18_gather_kernel(
        (nb * t ** 3,), (64,),
        (cells.pos4, cells.offsets, origins, mask, time_code, phi, phi1,
         vel[0], vel[1], vel[2],
         np.int32(nb), np.int32(cells.N), np.int32(q), np.int32(pad),
         np.int32(t), np.int32(box), np.int32(ratio),
         np.float64(-0.5 * q * scale / box ** 3),
         np.float64(0.5 * q / ratio * scale),
         np.float64(dts[0]), np.float64(dts[1]),
         np.float64(dts[2]), np.float64(dts[3]),
         stage_salt(stage)))


CUDA = dither_source + bcc18_source + r'''
__device__ __forceinline__ void tsc1d(float t, int* c, float* w)
{
    float n = floorf(t + 0.5f);
    float d = t - n;
    *c = (int)n;
    w[0] = 0.5f * (0.5f - d) * (0.5f - d);
    w[1] = 0.75f - d * d;
    w[2] = 0.5f * (0.5f + d) * (0.5f + d);
}

extern "C" {

__global__ void deposit(
    const float4* __restrict__ pos4,
    const int* __restrict__ offsets,
    const int* __restrict__ origins,
    const unsigned char* __restrict__ mask,
    float* __restrict__ rho,
    int nb, int N, int q, int pad, int t, int box, int wrap)
{
    int hc = (pad + q - 1) / q;       /* halo root cells per side */
    int nbr = t + 2 * hc;
    int nsub = nbr * nbr * nbr;
    int b = blockIdx.x / nsub;
    if (b >= nb) return;
    int s = blockIdx.x % nsub;
    int cz = s / (nbr * nbr) - hc;
    int cy = (s / nbr) % nbr - hc;
    int cx = s % nbr - hc;
    int gz = (origins[3 * b] + cz + N) % N;
    int gy = (origins[3 * b + 1] + cy + N) % N;
    int gx = (origins[3 * b + 2] + cx + N) % N;
    long long cid = ((long long)gz * N + gy) * N + gx;
    if (!mask[cid]) return;
    long long box3 = (long long)box * box * box;

    for (int p = offsets[cid] + threadIdx.x; p < offsets[cid + 1];
         p += blockDim.x) {
        float4 u = pos4[p];
        float fx = ((float)cx + u.x) * (float)q + (float)pad;
        float fy = ((float)cy + u.y) * (float)q + (float)pad;
        float fz = ((float)cz + u.z) * (float)q + (float)pad;
        /* Unwrapped: outside the halo the correction is dead — skip,
           never wrap (module docstring). */
        if (!wrap && (fx < 2.0f || fx >= (float)(box - 2)
                   || fy < 2.0f || fy >= (float)(box - 2)
                   || fz < 2.0f || fz >= (float)(box - 2))) continue;
        for (int sh = 0; sh < 2; sh++) {
            float shift = 0.5f * (float)sh;
            int ix, iy, iz;
            float wx[3], wy[3], wz[3];
            tsc1d(fx - shift, &ix, wx);
            tsc1d(fy - shift, &iy, wy);
            tsc1d(fz - shift, &iz, wz);
            float* g = rho + ((long long)b * 2 + sh) * box3;
            for (int az = 0; az < 3; az++) {
                int nz = iz - 1 + az;
                if (wrap) nz = (nz + box) % box;
                for (int ay = 0; ay < 3; ay++) {
                    int ny = iy - 1 + ay;
                    if (wrap) ny = (ny + box) % box;
                    float wzy = wz[az] * wy[ay];
                    for (int ax = 0; ax < 3; ax++) {
                        int nx = ix - 1 + ax;
                        if (wrap) nx = (nx + box) % box;
                        atomicAdd(
                            &g[((long long)nz * box + ny) * box + nx],
                            wzy * wx[ax]);
                    }
                }
            }
        }
    }
}

/* The BCC18 force of both branches' potential, branch s read as the
   same phase and branch 1 - s as the other, child minus parent;
   interior targets only, so every child stencil node lies inside the
   box (the parent's wrap: the local universe is periodic). */
__global__ void gather_kick_bcc18(
    const float4* __restrict__ pos4,
    const int* __restrict__ offsets,
    const int* __restrict__ origins,
    const unsigned char* __restrict__ mask,
    const unsigned char* __restrict__ time_code,
    const float* __restrict__ phi,
    const float* __restrict__ phi1,
    int* __restrict__ vx,
    int* __restrict__ vy,
    int* __restrict__ vz,
    int nb, int N, int q, int pad, int t, int box, int ratio,
    double kick, double kick1,
    double dt0, double dt1, double dt2, double dt3, unsigned int salt)
{
    int nsub = t * t * t;
    int b = blockIdx.x / nsub;
    if (b >= nb) return;
    int s = blockIdx.x % nsub;
    int cz = s / (t * t);
    int cy = (s / t) % t;
    int cx = s % t;
    int gz = (origins[3 * b] + cz) % N;
    int gy = (origins[3 * b + 1] + cy) % N;
    int gx = (origins[3 * b + 2] + cx) % N;
    long long cid = ((long long)gz * N + gy) * N + gx;
    if (!mask[cid]) return;
    long long box3 = (long long)box * box * box;
    long long plane = (long long)box * box;
    int bh = box / ratio;
    long long bh3 = (long long)bh * bh * bh;
    long long plane1 = (long long)bh * bh;

    for (int p = offsets[cid] + threadIdx.x; p < offsets[cid + 1];
         p += blockDim.x) {
        double dt = dt0;
        if (time_code) {
            int code = time_code[p];
            dt = code == 0 ? dt0 : code == 1 ? dt1 : code == 2 ? dt2 : dt3;
        }
        if (dt == 0.0) continue;
        float4 u = pos4[p];
        float fx = ((float)cx + u.x) * (float)q + (float)pad;
        float fy = ((float)cy + u.y) * (float)q + (float)pad;
        float fz = ((float)cz + u.z) * (float)q + (float)pad;
        float f[3] = {0.0f, 0.0f, 0.0f};
        float f1[3] = {0.0f, 0.0f, 0.0f};
        for (int sh = 0; sh < 2; sh++) {
            float shift = 0.5f * (float)sh;
            int ix, iy, iz;
            float wx[3], wy[3], wz[3];
            tsc1d(fx - shift, &ix, wx);
            tsc1d(fy - shift, &iy, wy);
            tsc1d(fz - shift, &iz, wz);
            Bcc18Axis x = bcc18_axis(wx, ix, sh, box);
            Bcc18Axis y = bcc18_axis(wy, iy, sh, box);
            Bcc18Axis z = bcc18_axis(wz, iz, sh, box);
            bcc18_sum(phi + ((long long)b * 2 + sh) * box3,
                      phi + ((long long)b * 2 + 1 - sh) * box3,
                      plane, box, x, y, z, f);
            /* the parent on the root lattice */
            tsc1d(fx / (float)ratio - 0.5f - shift, &ix, wx);
            tsc1d(fy / (float)ratio - 0.5f - shift, &iy, wy);
            tsc1d(fz / (float)ratio - 0.5f - shift, &iz, wz);
            x = bcc18_axis(wx, ix, sh, bh);
            y = bcc18_axis(wy, iy, sh, bh);
            z = bcc18_axis(wz, iz, sh, bh);
            bcc18_sum(phi1 + ((long long)b * 2 + sh) * bh3,
                      phi1 + ((long long)b * 2 + 1 - sh) * bh3,
                      plane1, bh, x, y, z, f1);
        }
        unsigned int kx = __float_as_uint(u.x);
        unsigned int ky = __float_as_uint(u.y);
        unsigned int kz = __float_as_uint(u.z);
        vx[p] += (int)floor(dt * (kick * (double)f[0] + kick1 * (double)f1[0])
                            + dither(lane(kx, ky, kz, 0u), salt));
        vy[p] += (int)floor(dt * (kick * (double)f[1] + kick1 * (double)f1[1])
                            + dither(lane(kx, ky, kz, 1u), salt));
        vz[p] += (int)floor(dt * (kick * (double)f[2] + kick1 * (double)f1[2])
                            + dither(lane(kx, ky, kz, 2u), salt));
    }
}

}  /* extern "C" */
'''

module = cp.RawModule(code=CUDA)
deposit_kernel = module.get_function("deposit")
bcc18_gather_kernel = module.get_function("gather_kick_bcc18")
