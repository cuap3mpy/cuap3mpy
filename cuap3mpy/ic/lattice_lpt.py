"""Fast GPU 2LPT initial conditions for a periodic particle box.

Notation: ``psi`` is the LPT displacement field, ``x = q + D1 psi1
- D2 psi2``; ``D1/D2/f1/f2`` are the LPT growth factors and rates
(``cosmo.lpt_growth``); ``kfund = 2 pi / L`` the fundamental mode;
``Npad = 3N/2`` the anti-aliasing padded grid.  Converters are ``x2y``
style: ``psi2box``, ``hmpc2v``.

Mode coloring evaluates the reference Eisenstein--Hu spectrum
(``core/linear_power.py``) on the GPU — one implementation of the
physics.  Spectral grids live in rFFT layout ``[ix, iy, iz]`` with
signed ``ix/iy`` and ``iz`` the half axis; ``Nparent`` restricts phases
from a coarser-sampled parent realization for same-IC studies.
"""

import math

import numpy as np
import cupy as cp

from ..core.particles import device_source
from ..gravity.root_pm.solver import InplaceFFT
from ..streaming.host import HostParticles


def launch(kernel, n, args):
    if n:
        kernel(((n + 255) // 256,), (256,), args)


# ==============================================================
# Spectral grids
# ==============================================================

def signed_modes(n):
    """Signed integer mode index along a full FFT axis, float32."""
    s = cp.arange(n, dtype=cp.float32)
    return cp.where(s <= n // 2, s, s - n)


def spectral_k2(n, kfund):
    """``|k|^2`` on the rFFT grid, float32."""
    s = signed_modes(n)
    half = cp.arange(n // 2 + 1, dtype=cp.float32)
    return (kfund * kfund) * (
        s[:, None, None]**2 + s[None, :, None]**2
        + half[None, None, :]**2)


def truncate_modes(src, n, scale):
    """Keep the modes an n-grid resolves; its Nyquist planes stay zero."""
    half = n // 2
    nsrc = src.shape[0]
    lo = slice(0, half)
    hi = slice(half + 1, None)
    hi_src = slice(nsrc - half + 1, None)
    out = cp.zeros((n, n, half + 1), dtype=src.dtype)
    out[lo, lo, :half] = src[lo, lo, :half]
    out[lo, hi, :half] = src[lo, hi_src, :half]
    out[hi, lo, :half] = src[hi_src, lo, :half]
    out[hi, hi, :half] = src[hi_src, hi_src, :half]
    out *= scale
    return out


# ==============================================================
# Linear density modes
# ==============================================================

def linear_density_modes(N, L_hmpc, Pk, seed, fixed=False, inverted=False):
    """Generate z=0-normalized colored R2C density modes on the GPU.

    ``fixed`` sets every white-noise modulus to its rms N^1.5
    (<|w_k|^2> = N^3 for unit-variance noise), so each mode carries
    exactly P(k) and only the phases are random; ``inverted`` shifts
    every phase by pi (delta_L -> -delta_L), the partner of a pair.
    """
    rng = cp.random.default_rng(seed)
    noise = rng.standard_normal((N, N, N), dtype=cp.float32)
    delta_k = cp.fft.rfftn(noise)
    del noise

    sign = 1.0
    if inverted:
        sign = -1.0
    k2 = spectral_k2(N, 2.0 * np.pi / L_hmpc)
    # Colour in kx slabs: the float64 transfer function holds ~10
    # grid-sized temporaries (4 GB each at N=1008).
    slab = max(1, 2**25 // (N * (N // 2 + 1)))
    for x0 in range(0, N, slab):
        k = cp.sqrt(k2[x0:x0 + slab])
        colour = (
            sign * math.sqrt(Pk.A) * k ** (0.5 * Pk.ns) * Pk.transfer(k)
            * (N / L_hmpc) ** 1.5
        ).astype(cp.float32)
        if fixed:
            amp = cp.abs(delta_k[x0:x0 + slab])
            # amp = 0 only by chance at k = 0, whose colour is zero
            colour *= cp.where(amp > 0, N**1.5 / amp, 0.0).astype(cp.float32)
            del amp
        delta_k[x0:x0 + slab] *= colour
        del k, colour
    return delta_k, k2


def linear_density_modes_from_parent(N, Nparent, L_hmpc, Pk, seed,
                                     fixed=False, inverted=False):
    """Restrict a parent realization to an exactly phase-matched child grid.

    FFT coefficients scale as N**3 under CuPy's unnormalized forward
    transform, so the truncation carries ``(N / Nparent)**3``.
    """
    if Nparent == N:
        return linear_density_modes(N, L_hmpc, Pk, seed, fixed, inverted)

    parent_delta_k, parent_k2 = linear_density_modes(
        Nparent, L_hmpc, Pk, seed, fixed, inverted)
    del parent_k2
    delta_k = truncate_modes(parent_delta_k, N, (N / Nparent) ** 3)
    del parent_delta_k
    return delta_k, spectral_k2(N, 2.0 * np.pi / L_hmpc)


# ==============================================================
# 2LPT source
# ==============================================================

def second_order_source(delta_k, k2, N, L_hmpc, slab=32):
    """The 3/2-padded, de-aliased 2LPT source ``1/2 [(tr H)^2 - tr H^2]``
    on the N grid, with the padded Hessians half-transformed to host
    memory (slab decomposition along x) -- the padded meshes do not
    fit the card beyond N = 512.

    Stage 1  per Hessian: modes on the N grid, pad + inverse FFT along x
             only; host array ``fields[m](x, ky, kz)`` with x on the 3N/2
             grid, (ky, kz) still the N grid without Nyquist planes.
    Stage 2  per slab of x planes: pad + inverse 2D FFT the six planes,
             form the source, forward 2D FFT + truncate to the N grid,
             written back into the consumed slab of ``fields[0]``.
    Stage 3  forward FFT along x, truncate to N.

    Host peak 6 x (3N/2) N (N/2) complex64 (37 GB at N=1008), released
    on return; GPU holds delta_k, k2, one Hessian spectrum and slab
    buffers (~11 GB at N=1008).
    """
    Npad = 3 * N // 2
    half = N // 2
    kfund = 2.0 * np.pi / L_hmpc
    lo = slice(0, half)
    hi = slice(half + 1, None)
    hi_pad = slice(Npad - half + 1, None)
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

    fields = [np.empty((Npad, N, half), dtype=np.complex64)
              for m in range(6)]

    # Stage 1: pad + inverse transform along x, one ky chunk at a time.
    work_k = cp.empty_like(delta_k)
    for m in range(6):
        hessian_modes(delta_k, k2, work_k, kfund, pairs[m][0], pairs[m][1])
        for y0 in range(0, N, slab):
            y1 = min(y0 + slab, N)
            buf = cp.zeros((Npad, y1 - y0, half), dtype=cp.complex64)
            buf[lo] = work_k[lo, y0:y1, :half]
            buf[hi_pad] = work_k[hi, y0:y1, :half]
            buf *= (Npad / N) ** 3
            fields[m][:, y0:y1, :] = cp.asnumpy(cp.fft.ifft(buf, axis=0))
            del buf
    del work_k

    # Stage 2: (ky, kz) -> (y, z) per slab, product, back to (ky, kz).
    for x0 in range(0, Npad, slab):
        x1 = min(x0 + slab, Npad)
        trace = cp.zeros((x1 - x0, Npad, Npad), dtype=cp.float32)
        source = cp.zeros((x1 - x0, Npad, Npad), dtype=cp.float32)
        for m in range(6):
            plane = cp.asarray(fields[m][x0:x1])
            pad = cp.zeros((x1 - x0, Npad, Npad // 2 + 1), dtype=cp.complex64)
            pad[:, lo, :half] = plane[:, lo, :]
            pad[:, hi_pad, :half] = plane[:, hi, :]
            h = cp.fft.irfft2(pad, s=(Npad, Npad), axes=(1, 2))
            del plane, pad
            if m < 3:
                trace += h
                source -= 0.5 * h * h
            else:
                source -= h * h
            del h
        source += 0.5 * trace * trace
        del trace
        source_k = cp.fft.rfft2(source, axes=(1, 2))
        del source
        out = cp.zeros((x1 - x0, N, half), dtype=cp.complex64)
        out[:, lo, :] = source_k[:, lo, :half]
        out[:, hi, :] = source_k[:, hi_pad, :half]
        del source_k
        fields[0][x0:x1] = cp.asnumpy(out)
        del out
    del fields[1:]

    # Stage 3: forward transform along x, truncate to the N grid.
    source_k = cp.zeros((N, N, half + 1), dtype=cp.complex64)
    for y0 in range(0, N, slab):
        y1 = min(y0 + slab, N)
        buf = cp.fft.fft(cp.asarray(fields[0][:, y0:y1, :]), axis=0)
        source_k[lo, y0:y1, :half] = buf[lo]
        source_k[hi, y0:y1, :half] = buf[hi_pad]
        del buf
    del fields
    source_k *= (N / Npad) ** 3
    source_k[0, 0, 0] = 0.0
    return source_k


def hessian_modes(delta_k, k2, out, kfund, axis_i, axis_j):
    """``out = -k_i k_j / k^2 * delta_k`` (the Hessian of the potential)."""
    n = delta_k.shape[0]
    launch(hessian_modes_kernel, delta_k.size, (
        delta_k, k2, out,
        np.int32(n), np.int32(n // 2 + 1), np.uint64(delta_k.size),
        np.float32(kfund), np.int32(axis_i), np.int32(axis_j)))


def displacement_modes(delta_k, source2_k, k2, out, kfund, c1, c2, axis):
    """``out = i k_axis / k^2 * (c1 delta_k + c2 source2_k)``."""
    n = delta_k.shape[0]
    launch(displacement_modes_kernel, delta_k.size, (
        delta_k, source2_k, k2, out,
        np.int32(n), np.int32(n // 2 + 1), np.uint64(delta_k.size),
        np.float32(kfund), np.float32(c1), np.float32(c2),
        np.int32(axis)))


# ==============================================================
# Driver
# ==============================================================

def init_lattice_lpt(P, cosmo, Pk, seed=42, Nparent=None, host=False,
                     fixed=False, inverted=False):
    """Generate GPU-native 2LPT ICs into packed particle storage.

    ``fixed`` / ``inverted`` give paired-fixed ICs (Angulo & Pontzen
    2016): a pair is the same seed with ``fixed=True`` and ``inverted``
    False / True.  Inverting delta_L flips psi1 and leaves psi2, so the
    2LPT of the partner needs nothing else.

    Shares the simulation-owned linear spectrum with the timestep
    schedule.  Particles are numbered octant-major (``lattice_point``).
    With ``host`` the six components go to a ``HostParticles`` store,
    allocated once the source build's host transient is gone and
    returned; they pass through one device scratch, and ``P`` keeps
    only the quantum.
    """
    cfg = P.cfg
    N = cfg.Np
    npart = N**3

    L_hmpc = cfg.box_hmpc
    a_init = cosmo.a
    D1, D2, f1, f2 = cosmo.lpt_growth(a_init)
    kfund = 2.0 * np.pi / L_hmpc
    psi2box = 1.0 / L_hmpc
    hmpc2v = a_init**2 * cosmo.H(a_init) * (cfg.box_size / L_hmpc)

    if Nparent is None:
        delta_k, k2 = linear_density_modes(
            N, L_hmpc, Pk, seed, fixed, inverted)
    else:
        delta_k, k2 = linear_density_modes_from_parent(
            N, Nparent, L_hmpc, Pk, seed, fixed, inverted)
    source2_k = second_order_source(delta_k, k2, N, L_hmpc)
    # Cached FFT plans hold live work areas (4.8 GB at N = 1008): drop
    # them before particle storage claims the card.
    cp.fft.config.get_plan_cache().clear()
    psi_k = cp.empty_like(delta_k)

    idtype = np.uint64 if npart >= 2**32 else np.uint32
    if host:
        store = HostParticles(npart, ids=cfg.ids, id_dtype=idtype)
        scratch = cp.empty(npart, dtype=cp.uint32)
    else:
        pos = (cp.empty(npart, dtype=cp.uint32),
               cp.empty(npart, dtype=cp.uint32),
               cp.empty(npart, dtype=cp.uint32))
        vel = (cp.empty(npart, dtype=cp.int32),
               cp.empty(npart, dtype=cp.int32),
               cp.empty(npart, dtype=cp.int32))

    # Inplace C2R into psi_k itself: no input copy and no output grid
    # (cupy's irfftn needs both besides the work area, 4.1 GB each at
    # N = 1008, and ran that IC out of memory).  The transform is
    # unnormalized, so 1 / N^3 rides in the store scale.
    fft = InplaceFFT(N)
    for axis in range(3):
        # Displacement psi = D1 psi1 - D2 psi2, then position.
        displacement_modes(
            delta_k, source2_k, k2, psi_k, kfund, D1, -D2, axis)
        psi = fft.inverse(psi_k)
        q = scratch if host else pos[axis]
        launch(store_lattice_kernel, npart, (
            psi, q,
            np.int32(N), np.uint64(npart),
            np.float64(psi2box / N**3), np.int32(axis)))
        del psi
        if host:
            q.get(out=store.pos[axis])

        # Velocity dpsi/dt = D1 f1 psi1 - D2 f2 psi2, quantized in
        # P.dv (the a_init quantum -- this runs before any drift).
        displacement_modes(
            delta_k, source2_k, k2, psi_k, kfund,
            D1 * f1, -D2 * f2, axis)
        v = fft.inverse(psi_k)
        q = scratch.view(cp.int32) if host else vel[axis]
        launch(store_velocity_kernel, npart, (
            v, q, np.int32(N), np.uint64(npart),
            np.float64(hmpc2v / P.dv / N**3)))
        del v
        if host:
            q.get(out=store.vel[axis])

    del source2_k, delta_k, k2, psi_k, fft
    if cfg.ids:
        if host:
            if idtype == np.uint32:
                pid_dev = scratch
                launch(store_id32_kernel, npart,
                       (pid_dev, np.int32(N), np.uint64(npart)))
            else:
                pid_dev = cp.empty(npart, dtype=cp.uint64)
                launch(store_id64_kernel, npart,
                       (pid_dev, np.int32(N), np.uint64(npart)))
            pid_dev.get(out=store.pid)
            del pid_dev
        else:
            P.pid = cp.empty(npart, dtype=idtype)
            kernel = store_id32_kernel if idtype == np.uint32 else store_id64_kernel
            launch(kernel, npart, (P.pid, np.int32(N), np.uint64(npart)))
    cp.cuda.Device().synchronize()
    cp.fft.config.get_plan_cache().clear()
    if host:
        del scratch, q
    else:
        P.n = npart
        P.pos = pos
        P.vel = vel

    print(
        f"Lattice 2LPT IC: z_init={1 / a_init - 1:.1f}, "
        f"D1={D1:.6f}, D2={D2:.6e}, "
        f"box={cfg.box_size} (code units), N_part={npart}"
        + (
            ""
            if Nparent is None
            else f", phases restricted from N={Nparent}"
        )
    )
    if host:
        return store


# ==============================================================
# CUDA
# ==============================================================

CUDA = device_source + r"""
__device__ inline void rfft_mode(
    unsigned long long p, int ngrid, int nz,
    int &sx, int &sy, int &iz)
{
    iz = (int)(p % (unsigned long long)nz);
    unsigned long long plane = p / (unsigned long long)nz;
    int iy = (int)(plane % (unsigned long long)ngrid);
    int ix = (int)(plane / (unsigned long long)ngrid);
    sx = ix <= ngrid / 2 ? ix : ix - ngrid;
    sy = iy <= ngrid / 2 ? iy : iy - ngrid;
}

extern "C" __global__
void build_hessian_modes(
    const float2* delta_k,
    const float* k2,
    float2* hessian_k,
    int ngrid,
    int nz,
    unsigned long long nmodes,
    float kfund,
    int axis_i,
    int axis_j)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nmodes) return;

    int sx, sy, iz;
    rfft_mode(p, ngrid, nz, sx, sy, iz);
    int modes[3] = {sx, sy, iz};

    // A cross derivative touching a Nyquist plane has no well-defined
    // sign on the half spectrum; zero it.
    bool cross_nyquist =
        axis_i != axis_j
        && (modes[axis_i] == ngrid / 2 || modes[axis_j] == ngrid / 2);
    float kk = k2[p];
    if (kk == 0.0f || cross_nyquist) {
        hessian_k[p] = make_float2(0.0f, 0.0f);
        return;
    }

    float factor =
        kfund * kfund
        * (float)modes[axis_i] * (float)modes[axis_j] / kk;
    float2 value = delta_k[p];
    hessian_k[p] = make_float2(value.x * factor, value.y * factor);
}

extern "C" __global__
void build_lpt_displacement_modes(
    const float2* delta_k,
    const float2* source2_k,
    const float* k2,
    float2* psi_k,
    int ngrid,
    int nz,
    unsigned long long nmodes,
    float kfund,
    float c1,
    float c2,
    int axis)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nmodes) return;

    int sx, sy, iz;
    rfft_mode(p, ngrid, nz, sx, sy, iz);
    int modes[3] = {sx, sy, iz};
    int mode = modes[axis];

    float kk = k2[p];
    if (kk == 0.0f || mode == ngrid / 2) {   // own-axis Nyquist: no sign
        psi_k[p] = make_float2(0.0f, 0.0f);
        return;
    }

    float real = c1 * delta_k[p].x + c2 * source2_k[p].x;
    float imag = c1 * delta_k[p].y + c2 * source2_k[p].y;
    float factor = kfund * (float)mode / kk;
    psi_k[p] = make_float2(-imag * factor, real * factor);
}

/* Particle p's lattice point.  Particles are numbered octant-major --
   octant o = p / (nlat^3 / 8), bit 0 for x, 1 for y, 2 for z as in
   streaming.tiles -- so a lattice written in this order already sits
   in its tile's slice of the host store; within the octant z runs
   fastest.  Returns the point's index in the inplace C2R output (rows
   of nlat + 2 floats). */
__device__ inline unsigned long long lattice_point(
    unsigned long long p, int nlat, int cell[3])
{
    int half = nlat / 2;
    unsigned long long per_octant =
        (unsigned long long)half * half * half;
    int o = (int)(p / per_octant);
    unsigned long long r = p % per_octant;
    cell[2] = (int)(r % half) + (o >> 2) * half;
    r /= half;
    cell[1] = (int)(r % half) + ((o >> 1) & 1) * half;
    cell[0] = (int)(r / half) + (o & 1) * half;
    return ((unsigned long long)cell[0] * nlat + cell[1]) * (nlat + 2)
           + cell[2];
}

extern "C" __global__
void store_lattice_component(
    const float* psi,
    unsigned int* q,
    int nlat,
    unsigned long long npart,
    double psi2box,
    int axis)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    int cell[3];
    unsigned long long g = lattice_point(p, nlat, cell);
    double u = ((double)cell[axis] + 0.5) / (double)nlat
             + (double)psi[g] * psi2box;
    q[p] = encode_global(u);
}

/* Velocity component: the field value at the lattice point, quantized
   in double (the count reaches 2^31, past float32 integers). */
extern "C" __global__
void store_lattice_velocity(
    const float* v,
    int* q,
    int nlat,
    unsigned long long npart,
    double scale)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    int cell[3];
    unsigned long long g = lattice_point(p, nlat, cell);
    q[p] = (int)rint((double)v[g] * scale);
}

/* Lexicographic Lagrangian lattice ID (ix * N + iy) * N + iz. */
extern "C" __global__
void store_lattice_id32(
    unsigned int* pid,
    int nlat,
    unsigned long long npart)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    int cell[3];
    lattice_point(p, nlat, cell);
    pid[p] = (unsigned int)(
        ((unsigned long long)cell[0] * nlat + cell[1]) * nlat + cell[2]);
}

extern "C" __global__
void store_lattice_id64(
    unsigned long long* pid,
    int nlat,
    unsigned long long npart)
{
    unsigned long long p =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;

    int cell[3];
    lattice_point(p, nlat, cell);
    pid[p] = ((unsigned long long)cell[0] * nlat + cell[1]) * nlat + cell[2];
}
"""


module = cp.RawModule(code=CUDA)
hessian_modes_kernel = module.get_function("build_hessian_modes")
displacement_modes_kernel = module.get_function(
    "build_lpt_displacement_modes")
store_lattice_kernel = module.get_function("store_lattice_component")
store_velocity_kernel = module.get_function("store_lattice_velocity")
store_id32_kernel = module.get_function("store_lattice_id32")
store_id64_kernel = module.get_function("store_lattice_id64")
