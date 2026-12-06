"""
Particle container: fixed-point positions and fixed-point velocities.

Pure-CuPy SoA particle store, single-level, no MPI (one process, one GPU).
There is NO acceleration array: force modules apply impulses directly
during their evaluation.  Particle-mesh coupling lives with each gravity
implementation.

Positions are uint32 fixed point on the periodic box,

    x = (q + 0.5) * L / 2**32

so the quantum is L / 2**32 and periodic wrapping is uint32 overflow --
no wrap code exists.  The root-cell coordinate is ``(2q + 1) N >> 33``
(64-bit product, the cell of the bin center) and the in-cell fraction
the low 33 bits, for any N: the cell decomposition is a way of READING
the same integer, not stored state -- the sort key and the cell list
both derive it on the fly.  ``corner`` is the cell at which the
sub-box holding these particles begins -- (0, 0, 0) for the whole box,
the tile's corner when streaming -- and every kernel counts cells from
it, wrapped through the box: a tile reads the SAME integers as the
resident run, so fraction bits, short-range forces and dither draws
are identical.  ``drift`` deposits the
displacement in quanta with stochastic rounding, so coherent cold
flows cannot accumulate a systematic sub-quantum offset.

Velocities are int32 fixed point, ``p = q * dv``: the integer does the
accumulating (exact, order-free), floats only ever compute one
increment, ``q += rint(f * s)`` with the scale ``s = ... * dt / dv``
folded into each kick's prefactor.  The quantum ``dv = vmax * a / 2^31``
follows the expansion -- ``drift`` re-expresses the integers whenever
``a`` advances -- so the peculiar-velocity bound ``cfg.vmax`` is the one
knob, and resolution tracks the velocities that exist at each epoch.
Quantization noise after a full run is ~sqrt(n_round/12) * dv, orders
below the force accuracy.
"""

import cupy as cp
import numpy as np

from .dither import DRIFT, stage_salt, source as dither_source

qmax = 2.0 ** 31
span = 2.0 ** 32


class Particles:
    """Single-GPU N-body particle store."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.corner = (0, 0, 0)
        self.pos = tuple(cp.empty(0, dtype=cp.uint32) for comp in range(3))
        self.vel = tuple(cp.empty(0, dtype=cp.int32) for comp in range(3))
        self.pid = None
        a = cfg.a_init if cfg.cosmology else 1.0
        self.dv = cfg.vmax * a / qmax
        self.n = 0

    # -- Initialization --
    def load(self, px, py, pz, vx, vy, vz, pid=None):
        """Write positions and velocities (code units, float) into the
        container; both are rounded to their current quantum."""
        p = []
        for x in (px, py, pz):
            x = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64))
            # Position arrays arrive from external IC files.
            assert x.ndim == 1
            p.append(x)
        self.n = p[0].size
        self.pos = tuple(
            cp.empty(self.n, dtype=cp.uint32) for comp in range(3))
        launch(pack_kernel, self.n, (
            p[0], p[1], p[2],
            self.pos[0], self.pos[1], self.pos[2],
            np.float64(1.0 / self.cfg.box_size), np.int32(self.n)))
        self.vel = tuple(
            cp.rint(cp.asarray(v, dtype=cp.float64) / self.dv)
            .astype(cp.int32) for v in (vx, vy, vz))
        if pid is not None:
            self.pid = cp.ascontiguousarray(cp.asarray(pid))
        elif self.cfg.ids:
            idtype = cp.uint64 if self.n >= 2**32 else cp.uint32
            self.pid = cp.arange(self.n, dtype=idtype)
        else:
            self.pid = None

    def position(self):
        """The positions decoded to float64 code units."""
        scale = self.cfg.box_size / span
        return tuple((q + 0.5) * scale for q in self.pos)

    def velocity(self):
        """The velocities decoded to float64 code units."""
        return tuple(q * self.dv for q in self.vel)

    def kick_scale(self, pf):
        """Impulse prefactor of every table-force kick: force per unit
        table value is G pf m / dx^2, and 1/dv converts the impulse
        into velocity quanta."""
        cfg = self.cfg
        return cfg.G * pf * cfg.mp / (cfg.dx * cfg.dx * self.dv)

    # -- All-particle drift --

    def drift(self, dt, ratio=1.0):
        """Full-step position update; ``ratio`` is a_next / a_now --
        the velocity quantum grows with it and the kernel re-expresses
        the integers in the new one.  Also the overflow guard: every
        step passes through here."""
        for q in self.vel:
            # Physics invariant: a component near the int32 edge means
            # cfg.vmax was set below this simulation's velocities.
            assert max(int(q.max()), -int(q.min())) < 0.95 * qmax, (
                f"velocity within 5% of vmax = {self.cfg.vmax} km/s")
        launch(drift_kernel, self.n, (
            self.pos[0], self.pos[1], self.pos[2],
            self.vel[0], self.vel[1], self.vel[2],
            np.float64(self.dv * dt / self.cfg.box_size * span),
            np.float64(1.0 / ratio), np.int32(self.n), stage_salt(DRIFT)))
        self.dv *= ratio

    # -- Spatial sorting --

    def cell_key(self):
        """Flattened cell indices (iz * N + iy) * N + ix counted from
        the corner, read from the positions on the fly."""
        key = cp.empty(self.n, dtype=cp.int32)
        launch(key_kernel, self.n, (
            self.pos[0], self.pos[1], self.pos[2], key,
            np.int32(self.cfg.N), np.int32(self.corner[0]),
            np.int32(self.corner[1]), np.int32(self.corner[2]),
            np.int32(self.n)))
        return key

    def permute(self, arrays, order, spare):
        """Gather arrays through ``order`` with one rotating scratch per dtype."""
        out = []
        for src in arrays:
            dtype = src.dtype
            dst = spare.get(dtype)
            if dst is None or dst.size != self.n:
                dst = cp.empty(self.n, dtype=dtype)

            cp.take(src, order, out=dst)
            out.append(dst)
            spare[dtype] = src

        return tuple(out)

    def sort_by_cell(self):
        """Sort particles by cell index for better deposit performance.

        Buffer identities ROTATE (single-pass ping-pong gather):
        component references taken before a sort go stale -- re-fetch
        ``pos``/``vel`` afterward.  The returned permutation maps
        sorted indices to the previous particle order.
        """
        order = cp.argsort(self.cell_key())
        spare = {}

        self.pos = self.permute(self.pos, order, spare)
        self.vel = self.permute(self.vel, order, spare)
        if self.pid is not None:
            self.pid = self.permute((self.pid,), order, spare)[0]
        del spare
        return order


# Shared by every CUDA kernel that consumes fixed-point positions.
device_source = r'''
__device__ inline double cell_axis(unsigned int q, int N, int corner)
{
    /* Position in cell units from the corner, bin-center convention:
       (q + 0.5) N / 2^32 is exact in double (the product is below 2^44
       and the scale a power of two), minus the corner, wrapped through
       the box. */
    double u = ((double)q + 0.5) * ((double)N * (1.0 / 4294967296.0))
             - (double)corner;
    return u < 0.0 ? u + (double)N : u;
}

__device__ inline void cell_position(
    unsigned int qx, unsigned int qy, unsigned int qz,
    int N, int cx, int cy, int cz, double &ux, double &uy, double &uz)
{
    ux = cell_axis(qx, N, cx);
    uy = cell_axis(qy, N, cy);
    uz = cell_axis(qz, N, cz);
}

__device__ inline unsigned int root_cell(unsigned int q, int N)
{
    /* Cell of the bin center, floor((2q + 1) N / 2^33): exact for any N. */
    return (unsigned int)(((2ull * q + 1ull) * (unsigned long long)N) >> 33);
}

__device__ inline unsigned int cell_from(unsigned int q, int N, int corner)
{
    /* The root cell counted from the corner, wrapped. */
    return (root_cell(q, N) + (unsigned int)(N - corner)) % (unsigned int)N;
}

__device__ inline unsigned int encode_global(double u)
{
    /* u in box units; wrap to [0, 1) then scale onto the uint32 span.
       The clamp catches u * 2^32 rounding up to exactly 2^32. */
    u -= floor(u);
    double q = floor(u * 4294967296.0);
    if (q > 4294967295.0) q = 4294967295.0;
    return (unsigned int)q;
}
'''


CUDA = device_source + dither_source + r'''
extern "C" __global__
void pack_positions(
    const double* x, const double* y, const double* z,
    unsigned int* qx, unsigned int* qy, unsigned int* qz,
    double inv_L, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    qx[p] = encode_global(x[p] * inv_L);
    qy[p] = encode_global(y[p] * inv_L);
    qz[p] = encode_global(z[p] * inv_L);
}

extern "C" __global__
void cell_keys(
    const unsigned int* qx, const unsigned int* qy, const unsigned int* qz,
    int* key, int N, int cx, int cy, int cz, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    key[p] = (int)((cell_from(qz[p], N, cz) * (unsigned int)N
                    + cell_from(qy[p], N, cy)) * (unsigned int)N
                   + cell_from(qx[p], N, cx));
}

extern "C" __global__
void drift_particles(
    unsigned int* qx, unsigned int* qy, unsigned int* qz,
    int* vx, int* vy, int* vz,
    double dvdt_quanta, double inv_ratio, int n, unsigned int salt)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;

    /* Displacement in position quanta, deposited with stochastic
       rounding (unbiased, drawn from the pre-drift position); the
       uint32 addition wraps periodically. */
    unsigned int x = qx[p], y = qy[p], z = qz[p];
    qx[p] = x + (unsigned int)(long long)floor(
        (double)vx[p] * dvdt_quanta + dither(lane(x, y, z, 0u), salt));
    qy[p] = y + (unsigned int)(long long)floor(
        (double)vy[p] * dvdt_quanta + dither(lane(x, y, z, 1u), salt));
    qz[p] = z + (unsigned int)(long long)floor(
        (double)vz[p] * dvdt_quanta + dither(lane(x, y, z, 2u), salt));

    /* Re-express the velocities in the new quantum (dv grows by
       1 / inv_ratio): int32 fits double exactly, so the product is
       correctly rounded and rint picks the true nearest level. */
    vx[p] = (int)rint((double)vx[p] * inv_ratio);
    vy[p] = (int)rint((double)vy[p] * inv_ratio);
    vz[p] = (int)rint((double)vz[p] * inv_ratio);
}

'''


def launch(kernel, n, args):
    if n:
        kernel(((n + 255) // 256,), (256,), args)


module = cp.RawModule(code=CUDA)
pack_kernel = module.get_function("pack_positions")
key_kernel = module.get_function("cell_keys")
drift_kernel = module.get_function("drift_particles")
