"""TSC deposit/gather on the fine ``(2N)^3`` lattice.

Deposit:  P (packed positions) -> rho[z, y, x]
Gather:   (phi0, phi1) -> P.vel[0..2] += floor(dt F / dv + u), the BCC18
          force of both potential grids (fused kick, stochastically
          rounded -- see core.dither)

Grids are float32 in the padded inplace-FFT layout ``(2N, 2N, 2N + 2)``;
only the leading ``2N`` entries of the last axis are physical.  The fine
lattice has spacing ``H = dx/2`` with nodes at ``x = (m + 0.5) H``;
interlacing ``phase`` 1 shifts it by half a fine cell, 0.25 dx.  Cells
are counted from ``P.corner`` on the mesh of ``P.cfg`` (which also
gives ``dx`` and the particle mass); the grid's own size fixes the
lattice it covers.

TSC weights are computed in double from the packed positions (``t = x/h``
is O(2N); float32 loses ~1e-4 in the fractional offset), then the
27-point stencil accumulates in float32.

The BCC18 force is
          F = -(1/H) sum_v a_v sgn(v) Phi(x + v H/2), v over the shells
          (1,1,1) a = 2/15, (2,0,0) a = 1/6, (2,2,0) a = 1/60 (18 terms
          per component; (1,1,1) lands on the other phase), at the 27
          TSC nodes of each phase.  Summed separably: per axis t the TSC
          row, d / e its +-1 difference / sum, D / S the other-phase
          difference / sum, so Fx(same) = d_x (t_y t_z/6 + (e_y t_z
          + t_y e_z)/60) and Fx(other) = 2/15 D_x S_y S_z: 5^3 + 4^3
          reads per phase.
"""

import cupy as cp
import numpy as np

from ...core.dither import PM, stage_salt, source as dither_source
from ...core.particles import device_source


def allocate_grid(cfg):
    n = 2 * cfg.N
    return cp.zeros((n, n, n + 2), dtype=cp.float32)


def deposit_tsc(P, rho, phase):
    """TSC-deposit all particle masses on interlacing phase ``phase``
    (accumulates: the caller clears)."""
    n = rho.shape[0]
    deposit_kernel(((P.n + 255) // 256,), (256,), (
        P.pos[0], P.pos[1], P.pos[2],
        rho, np.float64(P.cfg.mp),
        np.int32(phase), np.float64(P.cfg.dx),
        np.int32(P.cfg.N), np.int32(P.corner[0]),
        np.int32(P.corner[1]), np.int32(P.corner[2]),
        np.int32(n), np.int32(n + 2), np.int32(P.n)))


def gather_kick_bcc18(P, phi0, phi1, dt):
    """Kick all three velocity components with the BCC18 force of the
    two potential grids (fine spacing H = dx/2)."""
    n = phi0.shape[0]
    bcc18_kernel(((P.n + 255) // 256,), (256,), (
        P.pos[0], P.pos[1], P.pos[2], phi0, phi1,
        P.vel[0], P.vel[1], P.vel[2],
        np.float64(-2.0 / P.cfg.dx * dt / P.dv), stage_salt(PM),
        np.float64(P.cfg.dx), np.int32(P.cfg.N), np.int32(P.corner[0]),
        np.int32(P.corner[1]), np.int32(P.corner[2]),
        np.int32(n), np.int32(n + 2), np.int32(P.n)))


# The BCC18 stencil fused with a TSC gather, shared by every BCC18 gather
# (the root here, the patch mesh in ``short_range.mesh``).  The caller
# takes each axis's TSC row (w on nodes m-1..m+1) for target phase s,
# turns it into ``bcc18_axis`` weights, and ``bcc18_sum`` adds
# sum_v a_v sgn(v) Phi(x + v H/2) (the force is minus this over H) from
# the same- and other-phase potential grids, node (z, y, x) at
# z plane + y row + x.
bcc18_source = r'''
struct Bcc18Axis {
    float t[5], d[5], e[5], D[4], S[4];
    int same[5], other[4];
};

/* t: the TSC row on nodes m-2..m+2 (t[0] = t[4] = 0); d / e: its +-1
   difference / sum there; D / S: the other-phase difference / sum on
   nodes m-2+s..m+1+s.  Node indices wrapped into [0, n). */
__device__ inline Bcc18Axis bcc18_axis(const float w3[3], int m, int s, int n)
{
    Bcc18Axis a;
    float w[7] = {0.0f, 0.0f, w3[0], w3[1], w3[2], 0.0f, 0.0f};
    for (int b = 0; b < 5; ++b) {
        a.t[b] = w[b + 1];
        a.d[b] = w[b] - w[b + 2];
        a.e[b] = w[b] + w[b + 2];
        int i = (m - 2 + b) % n;
        a.same[b] = i < 0 ? i + n : i;
    }
    for (int c = 0; c < 4; ++c) {
        a.D[c] = w[c + 1] - w[c + 2];
        a.S[c] = w[c + 1] + w[c + 2];
        int i = (m - 2 + s + c) % n;
        a.other[c] = i < 0 ? i + n : i;
    }
    return a;
}

/* Fx(same) = d_x (t_y t_z / 6 + (e_y t_z + t_y e_z) / 60),
   Fx(other) = 2/15 D_x S_y S_z; Fy and Fz by the axis swap. */
__device__ inline void bcc18_sum(
    const float* same, const float* other, long long plane, long long row,
    const Bcc18Axis& x, const Bcc18Axis& y, const Bcc18Axis& z, float f[3])
{
    for (int c = 0; c < 5; ++c) {
        for (int b = 0; b < 5; ++b) {
            float yz = y.t[b] * z.t[c] / 6.0f
                     + (y.e[b] * z.t[c] + y.t[b] * z.e[c]) / 60.0f;
            float gy = y.d[b] * (z.t[c] / 6.0f + z.e[c] / 60.0f);
            float hy = y.d[b] * z.t[c] / 60.0f;
            float gz = z.d[c] * (y.t[b] / 6.0f + y.e[b] / 60.0f);
            float hz = z.d[c] * y.t[b] / 60.0f;
            const float* r = same + z.same[c] * plane + y.same[b] * row;
            for (int a = 0; a < 5; ++a) {
                float phi = r[x.same[a]];
                f[0] += x.d[a] * yz * phi;
                f[1] += (x.t[a] * gy + x.e[a] * hy) * phi;
                f[2] += (x.t[a] * gz + x.e[a] * hz) * phi;
            }
        }
    }
    for (int c = 0; c < 4; ++c) {
        for (int b = 0; b < 4; ++b) {
            const float* r = other + z.other[c] * plane + y.other[b] * row;
            for (int a = 0; a < 4; ++a) {
                float phi = (2.0f / 15.0f) * r[x.other[a]];
                f[0] += x.D[a] * y.S[b] * z.S[c] * phi;
                f[1] += x.S[a] * y.D[b] * z.S[c] * phi;
                f[2] += x.S[a] * y.S[b] * z.D[c] * phi;
            }
        }
    }
}
'''

CUDA = device_source + dither_source + bcc18_source + r'''
__device__ inline int wrap(int i, int n)
{
    int r = i % n;
    return r < 0 ? r + n : r;
}

__device__ inline void tsc1d(
    double x, double dx, int phase, int &mc,
    double &wm, double &w0, double &wp)
{
    /* Interlacing: phase 1 sits half a fine cell (0.25 dx) off. */
    double h = 0.5 * dx;
    double t = (x - 0.25 * phase * dx) / h - 0.5;
    mc = (int)floor(t + 0.5);
    double d = t - mc;
    wm = 0.5 * (0.5 - d) * (0.5 - d);
    w0 = 0.75 - d * d;
    wp = 0.5 * (0.5 + d) * (0.5 + d);
}

__device__ inline long long idx(
    int k, int j, int i, int fine_n, int row_stride)
{
    return ((long long)k * fine_n + j) * row_stride + i;
}

extern "C" __global__ void deposit_tsc(
    const unsigned int* qx,
    const unsigned int* qy, const unsigned int* qz,
    float* rho, double mass,
    int phase, double dx,
    int N, int cx, int cy, int cz,
    int fine_n, int row_stride, int npart)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    double ux, uy, uz;
    cell_position(qx[p], qy[p], qz[p], N, cx, cy, cz, ux, uy, uz);

    int mx0, my0, mz0;
    double wxm, wx0, wxp, wym, wy0, wyp, wzm, wz0, wzp;
    tsc1d(ux * dx, dx, phase, mx0, wxm, wx0, wxp);
    tsc1d(uy * dx, dx, phase, my0, wym, wy0, wyp);
    tsc1d(uz * dx, dx, phase, mz0, wzm, wz0, wzp);

    float wx[3] = {
        (float)(mass * wxm), (float)(mass * wx0), (float)(mass * wxp)};
    float wy[3] = {(float)wym, (float)wy0, (float)wyp};
    float wz[3] = {(float)wzm, (float)wz0, (float)wzp};

    for (int ox = 0; ox < 3; ++ox) {
        int i = wrap(mx0 + ox - 1, fine_n);
        for (int oy = 0; oy < 3; ++oy) {
            int j = wrap(my0 + oy - 1, fine_n);
            for (int oz = 0; oz < 3; ++oz) {
                int k = wrap(mz0 + oz - 1, fine_n);
                atomicAdd(&rho[idx(k, j, i, fine_n, row_stride)],
                          wx[ox] * wy[oy] * wz[oz]);
            }
        }
    }
}

extern "C" __global__ void gather_kick_bcc18(
    const unsigned int* qx,
    const unsigned int* qy, const unsigned int* qz,
    const float* phi0, const float* phi1,
    int* vx, int* vy, int* vz, double kick, unsigned int salt, double dx,
    int N, int cx, int cy, int cz,
    int fine_n, int row_stride, int npart)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    double ux, uy, uz;
    cell_position(qx[p], qy[p], qz[p], N, cx, cy, cz, ux, uy, uz);

    float f[3] = {0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 2; ++s) {
        int mx, my, mz;
        double wxm, wx0, wxp, wym, wy0, wyp, wzm, wz0, wzp;
        tsc1d(ux * dx, dx, s, mx, wxm, wx0, wxp);
        tsc1d(uy * dx, dx, s, my, wym, wy0, wyp);
        tsc1d(uz * dx, dx, s, mz, wzm, wz0, wzp);
        float wx[3] = {(float)wxm, (float)wx0, (float)wxp};
        float wy[3] = {(float)wym, (float)wy0, (float)wyp};
        float wz[3] = {(float)wzm, (float)wz0, (float)wzp};
        Bcc18Axis x = bcc18_axis(wx, mx, s, fine_n);
        Bcc18Axis y = bcc18_axis(wy, my, s, fine_n);
        Bcc18Axis z = bcc18_axis(wz, mz, s, fine_n);
        bcc18_sum(s == 0 ? phi0 : phi1, s == 0 ? phi1 : phi0,
                  (long long)fine_n * row_stride, row_stride, x, y, z, f);
    }
    unsigned int a = qx[p], b = qy[p], c = qz[p];
    vx[p] += (int)floor(kick * (double)f[0] + dither(lane(a, b, c, 0), salt));
    vy[p] += (int)floor(kick * (double)f[1] + dither(lane(a, b, c, 1), salt));
    vz[p] += (int)floor(kick * (double)f[2] + dither(lane(a, b, c, 2), salt));
}
'''

module = cp.RawModule(code=CUDA)
deposit_kernel = module.get_function("deposit_tsc")
bcc18_kernel = module.get_function("gather_kick_bcc18")
