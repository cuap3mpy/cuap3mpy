"""Fit the core's 32-hat residual potential.

Symbols: lengths in root cells (dx = 1), Gm = 1, attractive potential;
q = 32 fine nodes per dx (phase spacing 1/q, phase 1 at +1/(2q) on every
axis), the parent q8 lattice ratio = 4 times coarser.  The residual
potential is

    Phi_res(r) = sum_j coeff_j hat_j(r),  hat_j(r) = max(1 - |r/dr - j|, 0),

dr = 1/64, j = 0..31, so it vanishes for r >= 0.5.  A selected pair
gets the patch child force C, the core mesh A coeff - G and the
analytic pair S(eps) - S(eps*):

    F = C - G + A coeff + [S(eps) - S(eps*)].

G is the q8 BCC18 read of the fluctuating part (1 - w) S8 of the parent
law (``fluct``), so C - G is the q8 read of w S8 (c rho), smooth and
nearly placement-free.  The fit (archived design, final_bcc18_solver
README section 5) is

    min_coeff  sum |A coeff - (F* - (C - G))|^2 / |F_phys|^2

in the 2 dx periodic box (the t = 1 block): F* periodic Ewald with the
nearest image softened by the fixed Gadget spline eps* = 0.07 dx, F_phys
the same at eps = 0.05 dx (a weight only); 8 source placements inside one
q8 cell, 32 Fibonacci directions, the archived radii, no target mask.
G here is the exact parent read, where the archive used the least-squares
lift D+ (see ``..patch.kernel``); the coefficients are refitted for it.
"""

import math
from ....cache import cache_root

import cupy as cp
import numpy as np

from ...reference import sample_periodic_ewald, softened_force
from ...root_pm.potential import revision
from ...root_pm.solver import bcc18_force
from ..patch.kernel import potential_spectra
from ..pairs.fit import mesh_eps, mesh_h, mesh_law, tag_float
from ....core.config import h_over_eps


q = 32                  # fine nodes per root cell
ratio = 4               # fine nodes per parent (q8) node
dr = 1.0 / 64.0         # hat spacing, root cells
nhat = 32               # hats j = 0..31: support r < 0.5
L = 2.0                 # fit box, root cells: the t = 1 block
weight_h = h_over_eps["gadget_spline"] * 0.05   # F_phys, weights only
rcond = 1.0e-10

radii = np.unique(np.concatenate((
    [0.002, 0.003, 0.005, 0.008, 0.01],
    np.arange(1, 41) / 64.0,
    [0.168, 0.374, 0.376, 0.4375])))
placements = 1.0 + 0.125 * np.random.default_rng(41).random((8, 3))
ndir = 32


def hat_potential(coeff, box):
    """sum_j coeff_j hat_j as the (same, plus, minus) channels on the
    box^3 fine lattice, [channel, z, y, x] float64 on the GPU: a phase-0
    source read on phase 0, on phase 1 (+1/2 node), and a phase-1 source
    read on phase 0 (-1/2 node)."""
    m = cp.arange(box, dtype=cp.float64)
    m = cp.where(m < box // 2, m, m - box)
    shifts = (0.0, 0.5, -0.5)
    out = cp.zeros((3, box, box, box), dtype=cp.float64)
    for ch in range(3):
        x = (m + shifts[ch]) / q
        r = cp.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2
                    + x[None, None, :] ** 2)
        for j in range(nhat):
            if coeff[j] != 0.0:
                out[ch] += float(coeff[j]) * cp.maximum(
                    1.0 - cp.abs(r / dr - j), 0.0)
    return out


def fluct(box):
    """1 - w on the parent rFFT grid (bh, bh, bh/2 + 1), bh = box/ratio:
    w = prod over axes of (sin 2k / 2k)^6, k = 2 pi m / box, the squared
    TSC window of the q8 lattice (float64 on the GPU)."""
    bh = box // ratio
    m = np.arange(bh)
    m = np.where(m < bh // 2, m, m - bh)
    w = np.sinc(4.0 * m / box) ** 6
    half = bh // 2 + 1
    smooth = w[:, None, None] * w[None, :, None] * w[None, None, :half]
    return cp.asarray(1.0 - smooth)


def fit_coefficients():
    """The 32 hat coefficients, float64 host."""
    box = int(L * q)
    bh = box // ratio
    dirs = sphere(ndir)
    U = (radii[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    w = 1.0 / np.linalg.norm(reference(U, weight_h), axis=1)
    Fstar = reference(U, mesh_h)

    # The smooth parent w S8 (c rho), read at the targets.
    S8 = cp.asarray(potential_spectra(int(4 * L), L)).astype(cp.complex128)
    smooth = S8 * (1.0 - fluct(box))
    rhohat = []
    b = []
    for p in range(len(placements)):
        X = placements[p]
        T = X[None, :] + U
        rhohat.append(cp.fft.rfftn(deposit(X, box, 1.0 / q, 0.0),
                                   axes=(-3, -2, -1)))
        rho8 = cp.fft.rfftn(deposit(X, bh, ratio / q, 0.5),
                            axes=(-3, -2, -1))
        parent = read(potential(rho8, smooth, bh), T, ratio / q, 0.5)
        b.append((Fstar - parent) * w[:, None])

    A = np.empty((len(placements), U.shape[0], 3, nhat))
    for j in range(nhat):
        onehot = np.zeros(nhat)
        onehot[j] = 1.0
        S = cp.fft.rfftn(hat_potential(onehot, box), axes=(-3, -2, -1))
        for p in range(len(placements)):
            T = placements[p][None, :] + U
            A[p, :, :, j] = read(potential(rhohat[p], S, box), T,
                                 1.0 / q, 0.0) * w[:, None]
    coeff = np.linalg.lstsq(
        A.reshape(-1, nhat), np.concatenate(b).reshape(-1),
        rcond=rcond)[0]
    return coeff


def reference(U, h):
    """Periodic Ewald force in the L box at U = target - source with the
    nearest image softened by the Gadget spline h, (m, 3) host."""
    r = np.linalg.norm(U, axis=1)
    F = sample_periodic_ewald(U, L)
    F += U / r[:, None] ** 3
    F += softened_force(-U, h, mesh_law)
    return F


def deposit(X, n, h, origin):
    """Both phases' TSC deposit of a unit source at X (xyz, root cells)
    on the n^3 lattice of spacing h, phase s node m at (m + origin +
    s/2) h; (2, n, n, n) [phase, z, y, x] float64 on the GPU."""
    rho = cp.zeros((2, n, n, n), dtype=cp.float64)
    for s in range(2):
        nodes, w = tsc(X / h - origin - 0.5 * s, n)
        for iz in range(3):
            for iy in range(3):
                for ix in range(3):
                    rho[s, int(nodes[2, iz]), int(nodes[1, iy]),
                        int(nodes[0, ix])] += w[2, iz] * w[1, iy] * w[0, ix]
    return rho


def potential(rhohat, S, n):
    """Both phase potentials of a deposit spectrum under the law S
    (same, plus, minus), real (2, n, n, n)."""
    P0 = 0.5 * (S[0] * rhohat[0] + S[2] * rhohat[1])
    P1 = 0.5 * (S[1] * rhohat[0] + S[0] * rhohat[1])
    return cp.fft.irfftn(cp.stack((P0, P1)), s=(n, n, n), axes=(-3, -2, -1))


def read(phi, T, h, origin):
    """0.5 sum_s TSC_s of the BCC18 force of ``phi`` at targets T (m, 3)
    xyz root cells; lattice as in ``deposit``.  (m, 3) host."""
    n = phi.shape[-1]
    out = cp.zeros((T.shape[0], 3), dtype=cp.float64)
    for s in range(2):
        F = bcc18_force((phi[0], phi[1]), s, 2.0 * h)
        nodes, w = tsc(T.T / h - origin - 0.5 * s, n)
        nodes = cp.asarray(nodes)
        w = cp.asarray(w)
        for iz in range(3):
            for iy in range(3):
                for ix in range(3):
                    wt = w[2, :, iz] * w[1, :, iy] * w[0, :, ix]
                    out += wt[:, None] * F[:, nodes[2, :, iz],
                                           nodes[1, :, iy],
                                           nodes[0, :, ix]].T
    return 0.5 * cp.asnumpy(out)


def tsc(t, n):
    """TSC nodes (n0 - 1, n0, n0 + 1) mod n and weights at lattice
    coordinates t; both t.shape + (3,)."""
    n0 = np.floor(t + 0.5)
    d = t - n0
    nodes = (n0[..., None].astype(np.int64) + np.arange(-1, 2)) % n
    w = np.stack((0.5 * (0.5 - d) ** 2, 0.75 - d * d,
                  0.5 * (0.5 + d) ** 2), axis=-1)
    return nodes, w


def sphere(n):
    """n Fibonacci directions (the archived fit's set)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    a = math.pi * (3.0 - math.sqrt(5.0)) * i
    rho = np.sqrt(1.0 - z * z)
    return np.stack((rho * np.cos(a), rho * np.sin(a), z), axis=1)


def cache_path():
    """The one fitted coefficient set for this root operator."""
    name = (
        f"core_q{q}_hat{nhat}_{mesh_law}_eps{tag_float(mesh_eps)}_"
        f"root{revision.replace('_', '-')}_bcc18-exact-v1.npz"
    )
    return cache_root / "fitted_core" / name
