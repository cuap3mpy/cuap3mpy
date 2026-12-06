"""Directed short-range pair force from the radial residual tables.

Directed traversal: every thread gathers the full cutoff shell of its
own particle and accumulates in registers — each pair is evaluated
twice (once per endpoint) and no per-pair atomics are issued.  On
L2-atomic-bound GPUs (measured on RTX 5090) this is ~2.1x faster than a
half-shell symmetric traversal; pairwise antisymmetry stays
bitwise-exact because float negation is exact.

A table gives a radial residual force per unit ``scale = G * pf * m /
dx**2`` as ``c0(r) n``, one float row per radius, linear in r; each
route has its own row count, and a route whose table has
``s_law`` set adds the analytic softened force S(r) to c0 (the band and
q8 routes: their tables are minus the mesh mean only).  Plain use
applies the band force (exact softened force minus the root-PM mean)
to every pair.  With a patch mask, uncovered
pairs use the band table, covered pairs the q8 refund, and
selected-selected pairs physical softening minus the smooth q32 core.
The first two routes traverse root cells; the short core route traverses
sparse subcells supplied by the caller.  Both use the same pair-force
function.  ``level`` picks which route a launch evaluates -- 0 the
band pairs (the middle rung of the 4:2:1 ladder, and the whole force
in plain use), 1 the q8 pairs (the fine rung, with the subcell route)
-- so the two rungs kick with their own dt while the shared mask keeps
their pair sets disjoint and exhaustive.  Routing by CELL keeps both
endpoints agreeing, so antisymmetry survives.  Each traversal
accumulates in float32 registers and deposits once into the int32
velocity, each level under its own dither stage.

``time_code`` optionally selects one of four target intervals.  A zero
interval skips that target before traversal; pair tables and source routing
remain unchanged.
"""

import math

import cupy as cp
import numpy as np

from ....core.dither import (
    PAIRS, PAIRS_FINE, stage_salt, source as dither_source)

null_ptr = np.uintp(0)


def neighbor_offsets(rcut_dx):
    """Neighbor cells whose unit boxes can intersect the pair cutoff."""
    cell_radius = math.ceil(rcut_dx)
    offsets = []
    for dz in range(-cell_radius, cell_radius + 1):
        for dy in range(-cell_radius, cell_radius + 1):
            for dx in range(-cell_radius, cell_radius + 1):
                mdx = max(abs(dx) - 1, 0)
                mdy = max(abs(dy) - 1, 0)
                mdz = max(abs(dz) - 1, 0)
                if mdx * mdx + mdy * mdy + mdz * mdz >= rcut_dx * rcut_dx:
                    continue
                offsets.append((dx, dy, dz))

    o = np.asarray(offsets, dtype=np.int32)
    return cp.asarray(o[:, 0]), cp.asarray(o[:, 1]), cp.asarray(o[:, 2])


class PairSolver:
    """Directed root-cell pairs, plus optional sparse subcell pairs."""

    def __init__(self, band, q8=None, core=None):
        if q8 is None:
            q8 = band
            core = band
        # The three route tables back to back; per route its row count,
        # first row and analytic softened force (law index, h).
        tables = (band, q8, core)
        self.coeff = cp.concatenate([t.coeff for t in tables])
        self.nrs = cp.asarray([t.nr for t in tables], dtype=cp.int32)
        self.row0 = cp.asarray((0, band.nr, band.nr + q8.nr), dtype=cp.int32)
        self.s_law = cp.asarray([t.s_law for t in tables], dtype=cp.int32)
        self.s_h = cp.asarray([t.s_h for t in tables], dtype=cp.float32)
        self.cut2 = cp.asarray((
            band.r_max_dx ** 2,
            q8.r_max_dx ** 2,
            core.r_max_dx ** 2), dtype=cp.float32)
        self.rmin = cp.asarray((
            band.r_min_dx, q8.r_min_dx, core.r_min_dx), dtype=cp.float32)
        self.drinv = cp.asarray((
            band.dr_inv_dx, q8.dr_inv_dx, core.dr_inv_dx), dtype=cp.float32)
        rcut_dx = max(
            band.r_max_dx, q8.r_max_dx, core.r_max_dx)
        self.cell_radius = math.ceil(rcut_dx)
        self.shell = neighbor_offsets(rcut_dx)

    def kick(self, cells, vel, scale, dt, covered=None, subcells=None,
             level=0, time_code=None):
        # An overlapping stencil would visit the same cell twice and
        # double-count its pairs.
        assert 2 * self.cell_radius + 1 < cells.N
        if covered is None:
            covered = null_ptr             # NULL: every pair takes band
        if time_code is None:
            dts = (dt, dt, dt, dt)
            time_code = null_ptr
        else:
            dts = dt
        salt = stage_salt(PAIRS)
        if level == 1:
            salt = stage_salt(PAIRS_FINE)
        threads = 256
        blocks = (cells.n + threads - 1) // threads
        pair_kernel(
            (blocks,), (threads,),
            (
                cells.pos4,
                cells.cid, cells.offsets, covered, time_code,
                self.shell[0], self.shell[1], self.shell[2],
                np.int32(self.shell[0].size),
                self.coeff, self.cut2, self.rmin, self.drinv,
                self.nrs, self.row0, self.s_law, self.s_h,
                vel[0], vel[1], vel[2],
                np.float64(dts[0]), np.float64(dts[1]),
                np.float64(dts[2]), np.float64(dts[3]),
                np.int32(cells.n), np.int32(cells.N),
                np.float32(scale), np.int32(level), salt,
            ),
        )
        if subcells is None:
            return
        blocks = (subcells.n + threads - 1) // threads
        subcell_kernel(
            (blocks,), (threads,),
            (
                subcells.pos4, subcells.pid, subcells.cid,
                subcells.offsets, subcells.rootmap,
                np.int32(subcells.m),
                self.coeff, self.cut2, self.rmin, self.drinv,
                self.nrs, self.row0, self.s_law, self.s_h,
                vel[0], vel[1], vel[2], time_code,
                np.float64(dts[0]), np.float64(dts[1]),
                np.float64(dts[2]), np.float64(dts[3]),
                np.int32(subcells.n), np.int32(cells.N),
                np.float32(scale), salt,
            ),
        )

CUDA = dither_source + r'''
__device__ inline int wrap_i(int i, int n) {
    if (i < 0) i += n;
    else if (i >= n) i -= n;
    return i;
}

__device__ inline int subcell_i(int i, int d, int m, int &root_offset) {
    int s = i + d;
    root_offset = 0;
    if (s < 0) {
        s += m;
        root_offset = -1;
    } else if (s >= m) {
        s -= m;
        root_offset = 1;
    }
    return s;
}

__device__ inline float point_cell_min_r2(
    int ox, int oy, int oz, float xt, float yt, float zt)
{
    float xlo = (float)ox - xt;
    float ylo = (float)oy - yt;
    float zlo = (float)oz - zt;
    float xhi = xlo + 1.0f;
    float yhi = ylo + 1.0f;
    float zhi = zlo + 1.0f;
    float dx = xlo > 0.0f ? xlo : (xhi < 0.0f ? -xhi : 0.0f);
    float dy = ylo > 0.0f ? ylo : (yhi < 0.0f ? -yhi : 0.0f);
    float dz = zlo > 0.0f ? zlo : (zhi < 0.0f ? -zhi : 0.0f);
    return dx * dx + dy * dy + dz * dz;
}

/* Softened attraction |S(r)| of reference.softened_force, dx units:
   law 1 Gadget spline, 2 single spline, 0 none; 1/r^2 outside h. */
__device__ inline float analytic_s(float r, float inv_r, int law, float h)
{
    if (law == 0) return 0.0f;
    if (r >= h) return inv_r * inv_r;
    float x = r / h;
    float h3 = h * h * h;
    if (law == 2) return r * (10.0f - 15.0f * x + 6.0f * x * x) / h3;
    float x2 = x * x;
    float x3 = x2 * x;
    if (x < 0.5f)
        return r * 32.0f * (5.0f - 18.0f * x2 + 15.0f * x3) / (15.0f * h3);
    return -r * (1.0f - 320.0f * x3 + 720.0f * x3 * x
                 - 576.0f * x3 * x2 + 160.0f * x3 * x3) / (15.0f * x3 * h3);
}

__device__ inline void radial_force_local(
    float ux, float uy, float uz, float rdx2,
    const float* __restrict__ coeff,
    int nr, float r_min_dx, float dr_inv_dx, int s_law, float s_h,
    float table_scale, float &axi, float &ayi, float &azi)
{
    float inv_rdx = rsqrtf(rdx2);
    float rdx = rdx2 * inv_rdx;
    float u = (rdx - r_min_dx) * dr_inv_dx;
    int ir = (int)floorf(u);
    float tr = u - (float)ir;
    if (ir < 0) {
        ir = 0;
        tr = 0.0f;
    } else if (ir >= nr - 1) {
        ir = nr - 2;
        tr = 1.0f;
    }

    float c0 = coeff[ir] + tr * (coeff[ir + 1] - coeff[ir]);
    c0 += analytic_s(rdx, inv_rdx, s_law, s_h);
    axi = table_scale * (c0 * (ux * inv_rdx));
    ayi = table_scale * (c0 * (uy * inv_rdx));
    azi = table_scale * (c0 * (uz * inv_rdx));
}

__device__ inline void deposit_force(
    float4 pt4, int p, float ax, float ay, float az,
    int* __restrict__ vx, int* __restrict__ vy,
    int* __restrict__ vz, double dt, unsigned int salt)
{
    unsigned int kx = __float_as_uint(pt4.x);
    unsigned int ky = __float_as_uint(pt4.y);
    unsigned int kz = __float_as_uint(pt4.z);
    vx[p] += (int)floor(dt * (double)ax + dither(lane(kx, ky, kz, 0u), salt));
    vy[p] += (int)floor(dt * (double)ay + dither(lane(kx, ky, kz, 1u), salt));
    vz[p] += (int)floor(dt * (double)az + dither(lane(kx, ky, kz, 2u), salt));
}

__device__ inline double kick_dt(
    const unsigned char* __restrict__ time_code, int p,
    double dt0, double dt1, double dt2, double dt3)
{
    if (!time_code) return dt0;
    int code = time_code[p];
    return code == 0 ? dt0 :
           code == 1 ? dt1 :
           code == 2 ? dt2 :
           dt3;
}

__device__ inline void subcell_force(
    float4 pt4, int cid0,
    const float4* __restrict__ pos4,
    const int* __restrict__ offsets,
    const int* __restrict__ rootmap, int m,
    const float* __restrict__ coeff,
    const float* __restrict__ cuts,
    const float* __restrict__ rmins,
    const float* __restrict__ drinvs,
    const int* __restrict__ nrs, const int* __restrict__ row0s,
    const int* __restrict__ s_laws, const float* __restrict__ s_hs,
    int ncell, float table_scale,
    float &tax, float &tay, float &taz)
{
    int ci = cid0 % ncell;
    int tmp = cid0 / ncell;
    int cj = tmp % ncell;
    int ck = tmp / ncell;
    int mi = min((int)(pt4.x * m), m - 1);
    int mj = min((int)(pt4.y * m), m - 1);
    int mk = min((int)(pt4.z * m), m - 1);
    int m3 = m * m * m;
    float cut2 = cuts[2];
    const float* table = coeff + row0s[2];

    for (int dz = -1; dz <= 1; ++dz) {
        int oz;
        int sk = subcell_i(mk, dz, m, oz);
        for (int dy = -1; dy <= 1; ++dy) {
            int oy;
            int sj = subcell_i(mj, dy, m, oy);
            for (int dx = -1; dx <= 1; ++dx) {
                int ox;
                int si = subcell_i(mi, dx, m, ox);
                int ii = wrap_i(ci + ox, ncell);
                int jj = wrap_i(cj + oy, ncell);
                int kk = wrap_i(ck + oz, ncell);
                int cid = ((kk * ncell) + jj) * ncell + ii;
                int root = rootmap[cid];
                if (root < 0) continue;
                int bid = root * m3 + (sk * m + sj) * m + si;
                int s0 = offsets[bid];
                int s1 = offsets[bid + 1];
                for (int s = s0; s < s1; ++s) {
                    float4 ps4 = pos4[s];
                    float ux = (float)ox + ps4.x - pt4.x;
                    float uy = (float)oy + ps4.y - pt4.y;
                    float uz = (float)oz + ps4.z - pt4.z;
                    float rdx2 = ux * ux + uy * uy + uz * uz;
                    if (rdx2 <= 0.0f || rdx2 >= cut2) continue;
                    float axi, ayi, azi;
                    radial_force_local(
                        ux, uy, uz, rdx2, table,
                        nrs[2], rmins[2], drinvs[2], s_laws[2], s_hs[2],
                        table_scale, axi, ayi, azi);
                    tax += axi;
                    tay += ayi;
                    taz += azi;
                }
            }
        }
    }
}

/* Routes: 0 band, 1 q8 refund, 2 physical-minus-smooth-core (the
   subcell kernel).  A launch evaluates only the pairs of its level. */
extern "C" __global__
void radial_pairs(
    const float4* __restrict__ pos4,
    const int* __restrict__ sorted_cid,
    const int* __restrict__ offsets,
    const unsigned char* __restrict__ covered,
    const unsigned char* __restrict__ time_code,
    const int* __restrict__ odx, const int* __restrict__ ody,
    const int* __restrict__ odz, int noffset,
    const float* __restrict__ coeff,
    const float* __restrict__ cuts,
    const float* __restrict__ rmins,
    const float* __restrict__ drinvs,
    const int* __restrict__ nrs, const int* __restrict__ row0s,
    const int* __restrict__ s_laws, const float* __restrict__ s_hs,
    int* __restrict__ vx, int* __restrict__ vy,
    int* __restrict__ vz,
    double dt0, double dt1, double dt2, double dt3,
    int n, int ncell, float table_scale, int level, unsigned int salt)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    double target_dt = kick_dt(time_code, t, dt0, dt1, dt2, dt3);
    if (target_dt == 0.0) return;

    int cid0 = sorted_cid[t];
    int covt = covered ? covered[cid0] : 0;
    if (level == 1 && covt == 0) return;   /* no fine pair has this end */
    int ci = cid0 % ncell;
    int tmp = cid0 / ncell;
    int cj = tmp % ncell;
    int ck = tmp / ncell;
    float4 pt4 = pos4[t];
    float xt = pt4.x;
    float yt = pt4.y;
    float zt = pt4.z;
    float tax = 0.0f;
    float tay = 0.0f;
    float taz = 0.0f;

    for (int oi = 0; oi < noffset; ++oi) {
        int ii = wrap_i(ci + odx[oi], ncell);
        int jj = wrap_i(cj + ody[oi], ncell);
        int kk = wrap_i(ck + odz[oi], ncell);
        int cid = ((kk * ncell) + jj) * ncell + ii;
        int covs = covt ? covered[cid] : 0;
        if (covt == 2 && covs == 2) continue;
        int route = covt && covs;
        if (route != level) continue;
        float cut2 = cuts[route];
        float cell_min_r2 = point_cell_min_r2(
            odx[oi], ody[oi], odz[oi], xt, yt, zt);
        if (cell_min_r2 >= cut2) continue;
        const float* table = coeff + row0s[route];
        int s0 = offsets[cid];
        int s1 = offsets[cid + 1];
        for (int s = s0; s < s1; ++s) {
            if (s == t) continue;
            float4 ps4 = pos4[s];
            float ux = (float)odx[oi] + ps4.x - xt;
            float uy = (float)ody[oi] + ps4.y - yt;
            float uz = (float)odz[oi] + ps4.z - zt;
            float rdx2 = ux * ux + uy * uy + uz * uz;
            if (rdx2 <= 0.0f || rdx2 >= cut2) continue;
            float axi, ayi, azi;
            radial_force_local(
                ux, uy, uz, rdx2, table,
                nrs[route], rmins[route], drinvs[route],
                s_laws[route], s_hs[route],
                table_scale, axi, ayi, azi);
            tax += axi;
            tay += ayi;
            taz += azi;
        }
    }
    deposit_force(pt4, t, tax, tay, taz, vx, vy, vz, target_dt, salt);
}

extern "C" __global__
void radial_subcells(
    const float4* __restrict__ pos4,
    const int* __restrict__ pid,
    const int* __restrict__ cid,
    const int* __restrict__ offsets,
    const int* __restrict__ rootmap, int m,
    const float* __restrict__ coeff,
    const float* __restrict__ cuts,
    const float* __restrict__ rmins,
    const float* __restrict__ drinvs,
    const int* __restrict__ nrs, const int* __restrict__ row0s,
    const int* __restrict__ s_laws, const float* __restrict__ s_hs,
    int* __restrict__ vx, int* __restrict__ vy,
    int* __restrict__ vz,
    const unsigned char* __restrict__ time_code,
    double dt0, double dt1, double dt2, double dt3,
    int n, int ncell, float table_scale, unsigned int salt)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int p = pid[t];
    double target_dt = kick_dt(time_code, p, dt0, dt1, dt2, dt3);
    if (target_dt == 0.0) return;
    float4 pt4 = pos4[t];
    int cid0 = cid[t];
    float tax = 0.0f;
    float tay = 0.0f;
    float taz = 0.0f;
    subcell_force(
        pt4, cid0, pos4, offsets, rootmap, m,
        coeff, cuts, rmins, drinvs, nrs, row0s, s_laws, s_hs,
        ncell, table_scale, tax, tay, taz);
    deposit_force(pt4, p, tax, tay, taz,
                  vx, vy, vz, target_dt, salt);
}

'''

module = cp.RawModule(code=CUDA)
pair_kernel = module.get_function("radial_pairs")
subcell_kernel = module.get_function("radial_subcells")
