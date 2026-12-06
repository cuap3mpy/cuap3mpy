"""BCC18 root solver on the fine ``(2N)^3`` lattice.

density_hat:
    rho[2N, 2N, 2N + 2] float32 -> rhohat[2N, 2N, N + 1] complex64
    (inplace view of the same buffer)
potential:
    (rhohat0, rhohat1) -> (phi0, phi1), both in place: one multiply
    phihat0 = S rhohat0 + C conj(w) rhohat1, phihat1 = C w rhohat0
    + S rhohat1 (S, C the factored spectra of ``.potential``, w the
    half-cell carrier), then two C2R.  ``.mesh.gather_kick_bcc18``
    differences and gathers both grids at once.

Arrays in, arrays out: no particle knowledge here; the padded grid
layout contract lives in ``.mesh``.
"""

import cupy as cp
import numpy as np
from cupy.cuda import cufft

from ...core.config import Config
from .potential import load_potential, signed_modes


def potential_impulse(N, L):
    """The production root (same, plus, minus) potential impulses at
    dx = L/N, shape ``(3, 2N, 2N, 2N)`` [channel, z, y, x] float32 on
    the GPU.

    A unit source on interlace phase 0 gives same (read on phase 0) and
    plus (phase 1); a source on phase 1 read on phase 0 gives minus.  The
    solver runs with ``pf = 4/G``, removing the quarter factor while
    keeping the physical 1/dx scaling.
    """
    cfg = Config(N=N, box_size=L, cosmology=False)
    solver = PotentialSolver(cfg)
    n = 2 * N
    out = cp.empty((3, n, n, n), dtype=cp.float32)
    for source in range(2):
        rho = [cp.zeros((n, n, n + 2), dtype=cp.float32),
               cp.zeros((n, n, n + 2), dtype=cp.float32)]
        rho[source][0, 0, 0] = 1.0
        phi0, phi1 = solver.potential(
            solver.density_hat(rho[0]), solver.density_hat(rho[1]),
            4.0 / cfg.G)
        if source == 0:
            out[0] = phi0[..., :n]
            out[1] = phi1[..., :n]
        else:
            out[2] = phi0[..., :n]
    solver.free()
    return out


def root_impulse(N, L):
    """The production root (same, plus, minus) nodal force impulses at
    dx = L/N, shape ``(3, 3, 2N, 2N, 2N)`` [channel, comp, z, y, x]
    float32 on the GPU: the BCC18 differences of ``potential_impulse``
    (a phase-1 source reads ``same`` on phase 1 by translation)."""
    phi = potential_impulse(N, L)
    dx = L / N
    out = cp.empty((3, 3) + phi.shape[1:], dtype=cp.float32)
    out[0] = bcc18_force((phi[0], phi[1]), 0, dx)
    out[1] = bcc18_force((phi[0], phi[1]), 1, dx)
    out[2] = bcc18_force((phi[2], phi[0]), 0, dx)
    return out


def bcc18_force(phi, target, dx):
    """Nodal BCC18 force (3, n, n, n) [comp, z, y, x] on interlace phase
    ``target`` from the potential grids ``phi`` = (phase 0, phase 1):
    F = -(1/H) sum_v a_v sgn(v) Phi(x + v H/2), H = dx/2.  The node
    ``v H/2`` away lies on phase t = (target + v_x) mod 2 at index
    offset (target + v - t)/2.  The same stencil, fused with the TSC
    gather, is ``.mesh.gather_kick_bcc18``."""
    shells = {(1, 1, 1): 2 / 15, (0, 0, 2): 1 / 6, (0, 2, 2): 1 / 60}
    out = cp.zeros((3,) + phi[0].shape, dtype=phi[0].dtype)
    for vx in range(-2, 3):
        for vy in range(-2, 3):
            for vz in range(-2, 3):
                v = (vx, vy, vz)
                shell = tuple(sorted((abs(vx), abs(vy), abs(vz))))
                if shell not in shells:
                    continue
                t = (target + vx) % 2
                jx = (target + vx - t) // 2
                jy = (target + vy - t) // 2
                jz = (target + vz - t) // 2
                shifted = cp.roll(phi[t], (-jz, -jy, -jx), axis=(0, 1, 2))
                for c in range(3):
                    if v[c] != 0:
                        out[c] -= (2.0 / dx) * shells[shell] \
                            * float(np.sign(v[c])) * shifted
    return out


class PotentialSolver:
    """BCC18 root solver: two density spectra -> two potential grids."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.fine_n = 2 * cfg.N
        self.kernel = load_potential(cfg.N)
        k = signed_modes(self.fine_n)
        self.phase = cp.asarray(np.exp(
            (1j * np.pi / self.fine_n) * k).astype(np.complex64))
        self.fft = InplaceFFT(self.fine_n)

    def density_hat(self, rho):
        return self.fft.forward(rho)

    def potential(self, rhohat0, rhohat1, pf=1.0):
        """Overwrite both density spectra by the potential spectra and
        return the two real potential grids (the same buffers)."""
        n = self.fine_n
        scale = self.cfg.G * pf / (4.0 * self.cfg.dx * n**3)
        A = self.kernel
        launch3d(mix_kernel, n, n // 2 + 1, (
            rhohat0, rhohat1, A.Hsame, A.Bsame, A.Hcross, A.Bcross,
            self.phase, np.float32(scale), np.int32(n), np.int32(n // 2 + 1),
            np.int32(A.Bsame.shape[1]), np.int32(A.Bcross.shape[1])))
        return self.fft.inverse(rhohat0), self.fft.inverse(rhohat1)

    def free(self):
        """Drop FFT plans/workspace, retaining kernel factors."""
        self.fft = InplaceFFT(self.fine_n)


class InplaceFFT:
    """One inplace float32 ``2N`` R2C/C2R transform with shared workspace."""

    def __init__(self, fine_n):
        self.fine_n = fine_n
        self.r2c_plan = None
        self.c2r_plan = None

    def forward(self, real):
        if self.r2c_plan is None:
            self.build_r2c()
        n = self.fine_n
        out = real.view(cp.complex64).reshape(n, n, n // 2 + 1)
        self.r2c_plan.fft(real, out, cufft.CUFFT_FORWARD)
        return out

    def inverse(self, spectrum):
        if self.c2r_plan is None:
            self.build_c2r()
        n = self.fine_n
        out = spectrum.view(cp.float32).reshape(n, n, n + 2)
        self.c2r_plan.fft(spectrum, out, cufft.CUFFT_INVERSE)
        return out

    def build_r2c(self):
        n = self.fine_n
        self.r2c_plan = cufft.PlanNd(
            (n, n, n),
            (n, n, n + 2), 1, n * n * (n + 2),
            (n, n, n // 2 + 1), 1, n * n * (n // 2 + 1),
            cufft.CUFFT_R2C, 1, "C", 3, n // 2 + 1,
        )

    def build_c2r(self):
        # cufft's work area depends on whether n fits one of its
        # single-kernel radix templates, not on smoothness alone:
        # measured on a 5090, 1024 and 1008 need none (1008 runs at
        # 1.27x the 1024 time), while 1080 and 1152 need one full grid
        # and run ~2.7x slower.  New large n must be benchmarked.  Both
        # transforms need the same size, so hand the R2C plan's area to
        # the C2R plan while it is being built instead of allocating a
        # second one.
        if self.r2c_plan is None:
            self.build_r2c()
        workspace = self.r2c_plan.work_area

        def reuse(nbytes):
            if nbytes == workspace.mem.size:
                return workspace
            return cp.cuda.alloc(nbytes)

        with cp.cuda.using_allocator(reuse):
            n = self.fine_n
            plan = cufft.PlanNd(
                (n, n, n),
                (n, n, n // 2 + 1), 1, n * n * (n // 2 + 1),
                (n, n, n + 2), 1, n * n * (n + 2),
                cufft.CUFFT_C2R, 1, "C", 3, n,
            )

        assert plan.work_area.ptr == workspace.ptr
        self.c2r_plan = plan


def launch3d(kernel, fine_n, fine_nx, args):
    threads = (32, 4, 2)
    blocks = (
        (fine_nx + threads[0] - 1) // threads[0],
        (fine_n + threads[1] - 1) // threads[1],
        (fine_n + threads[2] - 1) // threads[2],
    )
    kernel(blocks, threads, args)


CUDA = r'''
#include <cuComplex.h>

/* BCC18: (rhohat0, rhohat1) -> (phihat0, phihat1) in place,
   phi0 = S rho0 + C conj(w) rho1,  phi1 = C w rho0 + S rho1. */
extern "C" __global__ void bcc18_mix(
    cuFloatComplex* rho0, cuFloatComplex* rho1,
    const float* Hsame, const float* Bsame,
    const float* Hcross, const float* Bcross,
    const cuFloatComplex* phase, float scale,
    int n, int nx, int rsame, int rcross)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;
    if (ix >= nx || iy >= n || iz >= n) return;
    long long id = ((long long)iz * n + iy) * nx + ix;

    if (ix == 0 && iy == 0 && iz == 0) {
        rho0[id] = make_cuFloatComplex(0.0f, 0.0f);
        rho1[id] = make_cuFloatComplex(0.0f, 0.0f);
        return;
    }

    long long hs = ((long long)iz * n + iy) * rsame;
    float same = 0.0f;
    for (int r = 0; r < rsame; r++) {
        same += Hsame[hs + r] * Bsame[(long long)ix * rsame + r];
    }
    long long hc = ((long long)iz * n + iy) * rcross;
    float cross = 0.0f;
    for (int r = 0; r < rcross; r++) {
        cross += Hcross[hc + r] * Bcross[(long long)ix * rcross + r];
    }

    cuFloatComplex w = cuCmulf(cuCmulf(phase[ix], phase[iy]), phase[iz]);
    cuFloatComplex cw = make_cuFloatComplex(cross * cuCrealf(w),
                                            cross * cuCimagf(w));
    cuFloatComplex a = rho0[id];
    cuFloatComplex b = rho1[id];
    cuFloatComplex s = make_cuFloatComplex(same, 0.0f);
    cuFloatComplex p0 = cuCaddf(cuCmulf(s, a), cuCmulf(cuConjf(cw), b));
    cuFloatComplex p1 = cuCaddf(cuCmulf(cw, a), cuCmulf(s, b));
    rho0[id] = make_cuFloatComplex(scale * cuCrealf(p0), scale * cuCimagf(p0));
    rho1[id] = make_cuFloatComplex(scale * cuCrealf(p1), scale * cuCimagf(p1));
}
'''

module = cp.RawModule(code=CUDA)
mix_kernel = module.get_function("bcc18_mix")
