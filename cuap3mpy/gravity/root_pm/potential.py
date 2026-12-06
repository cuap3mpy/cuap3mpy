"""BCC18 root potential: the same / cross potential spectra of the two
interlaced fine TSC lattices, as joint low-rank factors.

Symbols: fine lattice n = 2N, spacing H = dx/2, lengths in root cells
(dx = 1), Gm = 1, attractive (Phi < 0); phase 1 sits +H/2 on every axis.

    Phi(u) = periodic[-1/r] + [phi_g(r; 1.4) + 1/r]
             + sum_{a = 0,4,6} sum_{j = 1..6} c[a, j] A_a(u/r) b_j(r)

phi_g is the Gadget spline potential with support h = 1.4 dx, A0 = 1,
A4 = sum_i P4(n_i), A6 = sum_i P6(n_i), each over its RMS on 10000
Fibonacci directions, b_j(r) = max(1 - |r - r_j| / 0.5, 0) at
r_j = 0.5, 1, ..., 3 dx, the last one times t (3 - 2t),
t = (3.5 - r) / 0.5, on [3, 3.5) (the fitting code's taper; the archive
design note's t^2 (3 - 2t) is a typo).  The 18 c[a, j] are the archived
fit final_bcc18_solver/reference/bcc18_short_3.5_fit5_coeff.npz, made
for this kernel SAMPLED at the lattice offsets (0 same, +H/2 cross) and
differenced by BCC18; the band-limited -4 pi / k^2 version of the same
function gives 6x the force error (scripts/bcc18_kernel_sampling_check.py).

Split: the point part -erf(alpha r)/r, alpha = 2/dx, is an exact lattice
theta sum, a Q-node quadrature in tau of three separable 1D factors;
the rest (spline + 1/r, correction, -erfc(alpha r)/r) dies inside 8 dx
and is compressed by a TT-SVD.  Spectra, k = 0 dropped by the solver:

    Same[z, y, x]  = Hsame[z, y, r]  Bsame[x, r]
    Cross[z, y, x] = Hcross[z, y, r] Bcross[x, r]   (carrier
                     exp(i pi (kx + ky + kz) / n) removed: real)

with the rank set by a relative Frobenius tail of ``rank_tolerance``.
"""

import math
from ...cache import cache_root

import cupy as cp
import numpy as np


Q = 80
alpha = 2.0
spline_h = 1.4
support = 3.5
residual_n = 32
tt_tolerance = 1.0e-12
rank_tolerance = 1.0e-7
revision = "bcc18_theta80_alpha2_tt1em12_rank1em7_spline1p4_corr18_v1"

# c[a, j]: rows A0, A4, A6; columns the radial hats at r = 0.5 .. 3 dx.
correction = np.asarray((
    (-0.420135312623807, 0.038900382632122206, -0.007032022573168528,
     0.001913013610946153, -0.0005181451802658381, 0.00013508776557443663),
    (0.03065684812179414, -0.011160891768145656, 0.0006072713355519634,
     -0.00028174995786582624, 2.3004825955288768e-05,
     -2.3447854730258624e-05),
    (-0.06547253135461412, 0.01740464492425533, -0.0030078767579378896,
     0.0005427173134388903, -0.00014505220943457958,
     2.645644229161473e-05),
), dtype=np.float64)
# RMS of A0, A4, A6 over 10000 Fibonacci directions.
angular_norm = (1.0, 0.7637625489928036, 0.29417418598577666)


class RootKernel:
    """Four float32 factors of the same and cross spectra."""

    def __init__(self, Hsame, Bsame, Hcross, Bcross):
        self.Hsame = Hsame
        self.Bsame = Bsame
        self.Hcross = Hcross
        self.Bcross = Bcross


def signed_modes(n):
    """FFT-order modes with the even Nyquist represented as positive."""
    k = np.arange(n, dtype=np.float64)
    k[k > n // 2] -= n
    return k


def lattice_axes(n, bits):
    """Signed fine-lattice coordinates ``(x, y, z)`` in root cells."""
    j = np.arange(n, dtype=np.float64)
    j = np.where(j < n // 2, j, j - n)
    return (
        j[None, None, :] * 0.5 + bits[0] * 0.25,
        j[None, :, None] * 0.5 + bits[1] * 0.25,
        j[:, None, None] * 0.5 + bits[2] * 0.25,
    )


def svd_rank(sigma, cutoff):
    """Smallest positive rank whose discarded singular-value tail <= cutoff."""
    tail = np.sqrt(np.cumsum(sigma[::-1]**2)[::-1])
    keep = np.flatnonzero(tail > cutoff)
    return int(keep[-1]) + 1 if keep.size else 1


def tt_svd3(A):
    """Three-dimensional TT-SVD of the fixed compact residual."""
    n0, n1, n2 = A.shape
    cutoff = tt_tolerance * np.linalg.norm(A) / np.sqrt(2)

    U, sigma, Vh = np.linalg.svd(A.reshape(n0, n1 * n2), full_matrices=False)
    r1 = svd_rank(sigma, cutoff)
    G0 = U[:, :r1].reshape(1, n0, r1)
    tail = sigma[:r1, None] * Vh[:r1]

    U, sigma, Vh = np.linalg.svd(tail.reshape(r1 * n1, n2), full_matrices=False)
    r2 = svd_rank(sigma, cutoff)
    G1 = U[:, :r2].reshape(r1, n1, r2)
    G2 = (sigma[:r2, None] * Vh[:r2]).reshape(r2, n2, 1)
    return G0, G1, G2


def pad_core(core, n):
    """Place signed real-space core rows on the target periodic axis."""
    old_n = core.shape[1]
    j = np.arange(old_n)
    j = np.where(j < old_n // 2, j, j - old_n) % n
    padded = np.zeros((core.shape[0], n, core.shape[2]), dtype=core.dtype)
    padded[:, j, :] = core
    return padded


def gram_matrix(data):
    """Gram matrix of the implicit ``(z,y)`` factors."""
    Z, Y, Xpoint, Ures, Xres = data
    nq = Xpoint.shape[1]
    nr = Xres.shape[1]
    G = np.empty((nq + nr, nq + nr), dtype=np.float64)
    G[:nq, :nq] = (Z.T @ Z) * (Y.T @ Y)
    G[:nq, nq:] = np.einsum(
        "zq,yq,zyr->qr", Z, Y, Ures, optimize=True)
    G[nq:, :nq] = G[:nq, nq:].T
    G[nq:, nq:] = np.einsum(
        "zyr,zys->rs", Ures, Ures, optimize=True)
    return G


def load_potential(N):
    """Load the joint factors, building and caching them if absent."""
    path = cache_path(N)
    if not (path / "Bcross.npy").exists():
        kernel = build_potential(2 * N)
        save_cache(path, kernel)
    else:
        kernel = RootKernel(
            np.load(path / "Hsame.npy"),
            np.load(path / "Bsame.npy"),
            np.load(path / "Hcross.npy"),
            np.load(path / "Bcross.npy"),
        )
    return RootKernel(
        cp.asarray(kernel.Hsame),
        cp.asarray(kernel.Bsame),
        cp.asarray(kernel.Hcross),
        cp.asarray(kernel.Bcross),
    )


def build_potential(n):
    """The four host float32 factors without a dense table."""
    same, cross = point_factors(n)

    H, X = residual_factors(n, (0, 0, 0))
    Hsame, Bsame = compressed(columns(n, same, H, X, False))
    del H, X

    H, X = residual_factors(n, (1, 1, 1))
    Hcross, Bcross = compressed(columns(n, cross, H, X, True))
    return RootKernel(Hsame, Bsame, Hcross, Bcross)


def point_factors(n):
    """CP factors (Z[z,q], Y[y,q], X[x,q]) of -erf(alpha r)/r, same and
    demodulated cross.

    Poisson: the lattice spectrum of g sampled at spacing H is
    H^-3 sum_m g^(k + 2 pi m / H), and -4 pi exp(-q^2 / 4 alpha^2) / q^2
    = -4 pi int_{1/4 alpha^2}^inf exp(-tau' q^2) dtau'.  With
    tau = tau' (2 pi / H)^2 each axis is P(k) = sum_m exp(-tau (k/n + m)^2)
    and the spectrum is -1/(pi H) int dtau P P P; the cross offset H/2
    weights m by (-1)^m.
    """
    H = 0.5
    smin = np.log((2 * np.pi / H)**2 / (4 * alpha**2))
    smax = np.log(50 * n**2)
    x, weights = np.polynomial.legendre.leggauss(Q)
    s = (smin + smax) / 2 + (smax - smin) * x / 2
    tau = np.exp(s)
    weights *= (smax - smin) / 2 * tau

    m = np.arange(-7, 8, dtype=np.float64)
    u = signed_modes(n)[:, None, None] / n + m[None, None, :]
    g = np.exp(-tau[None, :, None] * u**2)
    sign = 1 - 2 * (np.abs(m) % 2)
    P = np.sum(g, axis=-1)
    D = np.sum(g * sign, axis=-1)
    scale = -1 / (np.pi * H)
    same = (P, P, scale * P * weights[None, :])
    cross = (D, D, scale * D * weights[None, :])
    return same, cross


def potential_lattice(n, bits):
    """Phi minus the point part on the signed fine lattice [z, y, x]
    (non-periodic: every term dies inside 8 dx)."""
    x, y, z = lattice_axes(n, bits)
    r = np.sqrt(x**2 + y**2 + z**2)
    nonzero = r > 0
    safe = np.where(nonzero, r, 1)

    # Gadget spline potential (h = 1.4) plus erf(alpha r) / r.
    q = r / spline_h
    qs = np.where(nonzero, q, 1)
    out = np.where(
        q < 0.5,
        -2.8 + 16 / 3 * q**2 - 48 / 5 * q**4 + 32 / 5 * q**5,
        np.where(
            q < 1,
            -3.2 + 1 / (15 * qs) + 32 / 3 * q**2 - 16 * q**3
            + 48 / 5 * q**4 - 32 / 15 * q**5,
            -1 / qs)) / spline_h
    erf = np.vectorize(math.erf)(alpha * r)
    out += np.where(nonzero, erf / safe, 2 * alpha / np.sqrt(np.pi))

    # Cubic harmonics on the radial hats (every hat vanishes at r = 0).
    S2 = (x**2 + y**2 + z**2) / safe**2
    S4 = (x**4 + y**4 + z**4) / safe**4
    S6 = (x**6 + y**6 + z**6) / safe**6
    A = (np.ones_like(r),
         (35 * S4 - 30 * S2 + 9) / 8 / angular_norm[1],
         (231 * S6 - 315 * S4 + 105 * S2 - 15) / 16 / angular_norm[2])
    for j in range(6):
        hat = np.maximum(1 - np.abs(r - 0.5 * (j + 1)) / 0.5, 0)
        if j == 5:
            t = np.clip((support - r) / 0.5, 0, 1)
            hat *= np.where(r >= support - 0.5, t * (3 - 2 * t), 1)
        for a in range(3):
            out += correction[a, j] * A[a] * hat
    return out


def residual_factors(n, bits):
    """Complex ``H[z,y,b], X[b,x]`` of the padded residual lattice."""
    source_n = min(n, residual_n)
    cores = tt_svd3(potential_lattice(source_n, bits))
    fourier = []
    for core in cores:
        fourier.append(np.fft.fft(pad_core(core, n), axis=1))
    H = np.einsum("za,ayb->zyb", fourier[0][0], fourier[1])
    X = fourier[2][:, :, 0]
    return H, X


def columns(n, point, H, X, cross):
    """Real point and residual columns of one spectrum (the potential is
    even: its spectrum is the real part of H X)."""
    Z, Y, Xpoint = point
    if cross:
        phase = np.exp(-1j * np.pi * signed_modes(n) / n)
        H = H * phase[:, None, None] * phase[None, :, None]
        X = X * phase[None, :]
    Ures = np.concatenate((H.real, H.imag), axis=2)
    Xres = np.concatenate((X.real.T, -X.imag.T), axis=1)
    return Z, Y, Xpoint, Ures, Xres


def compressed(data):
    """Float32 ``H[z,y,r], B[x,r]`` at the rank of ``rank_tolerance``."""
    Z, Y, Xpoint, Ures, Xres = data
    X = np.concatenate((Xpoint, Xres), axis=1)
    Qx, Rx = np.linalg.qr(X, mode="reduced")
    M = Rx @ gram_matrix(data) @ Rx.T
    M = (M + M.T) / 2
    eigenvalues, V = np.linalg.eigh(M)
    order = np.argsort(eigenvalues)[::-1]
    sigma = np.sqrt(np.maximum(eigenvalues[order], 0))
    V = V[:, order]
    rank = svd_rank(sigma, rank_tolerance * np.linalg.norm(sigma))
    C = Rx.T @ V[:, :rank]
    nq = Xpoint.shape[1]
    H = np.einsum("zq,yq,qr->zyr", Z, Y, C[:nq], optimize=True)
    H += np.einsum("zya,ar->zyr", Ures, C[nq:], optimize=True)
    return H.astype(np.float32), (Qx @ V[:, :rank]).astype(np.float32)


def cache_path(N):
    name = f"{revision}_N{N}_dtypefloat32"
    return cache_root / "root_potential" / name


def save_cache(path, kernel):
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "Hsame.npy", kernel.Hsame)
    np.save(path / "Bsame.npy", kernel.Bsame)
    np.save(path / "Hcross.npy", kernel.Hcross)
    np.save(path / "Bcross.npy", kernel.Bcross)
