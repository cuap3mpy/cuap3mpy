"""The exact reference forces: periodic Ewald and spline gravity.

This module DEFINES what the true force is; tables are fitted against
it and the accuracy scripts measure against it.

``sample_periodic_ewald`` is an independent finite-Ewald evaluator for
arbitrary off-lattice displacements.  It is validation truth, not a
second construction path for the production theta root operator.
"""

import math

import cupy as cp
import numpy as np
from cupyx.scipy.special import erfc

from ..core.config import h_over_eps


alpha_L = 5.0
nimages = 1
k_cut = 8


def sample_periodic_ewald(disp, L):
    """Periodic Ewald force at arbitrary displacements, shape (m, 3).

    Unit source mass, G = 1, attractive, float64 on the GPU; returns a
    host array.  The k = 0 mode is omitted (the neutralizing
    mean-density background of periodic gravity).
    """
    alpha = alpha_L / L
    disp = cp.ascontiguousarray(cp.asarray(disp, dtype=cp.float64))
    out = cp.zeros_like(disp)

    shifts = cp.arange(-nimages, nimages + 1, dtype=cp.float64) * L
    gx, gy, gz = cp.meshgrid(shifts, shifts, shifts, indexing="ij")
    images = cp.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)
    for i in range(len(images)):
        r = disp + images[i]
        r2 = cp.sum(r * r, axis=1)
        valid = r2 > 0.0
        safe = cp.where(valid, r2, 1.0)
        radius = cp.sqrt(safe)
        coef = (
            erfc(alpha * radius) / (safe * radius)
            + 2 * alpha / math.sqrt(math.pi)
            * cp.exp(-alpha**2 * safe) / safe
        )
        coef = cp.where(valid, coef, 0.0)
        out -= r * coef[:, None]

    h = cp.arange(-k_cut, k_cut + 1, dtype=cp.float64)
    hx, hy, hz = cp.meshgrid(h, h, h, indexing="ij")
    modes = cp.stack((hx.ravel(), hy.ravel(), hz.ravel()), axis=1)
    modes = modes[cp.any(modes != 0.0, axis=1)]
    kvecs = 2.0 * math.pi / L * modes
    k2 = cp.sum(kvecs * kvecs, axis=1)
    prefactor = (
        4.0 * math.pi / L ** 3
        * cp.exp(-k2 / (4.0 * alpha * alpha)) / k2
    )
    # One (m, modes) @ (modes, 3) product replaces the mode loop.
    out -= (cp.sin(disp @ kvecs.T) * prefactor[None, :]) @ kvecs
    return cp.asnumpy(out)


def softened_force(u, h, law):
    """Spline attraction at displacement ``u`` (source minus target)."""
    u = np.asarray(u, dtype=np.float64)
    shape = u.shape
    u = u.reshape(-1, 3)
    r2 = np.sum(u * u, axis=1)
    r = np.sqrt(r2)
    x = r / h
    invfac = np.zeros_like(r)
    far = x >= 1.0
    invfac[far] = 1.0 / (r2[far] * r[far])
    if law == "single_spline":
        near = ~far
        xn = x[near]
        invfac[near] = (
            10.0 - 15.0 * xn + 6.0 * xn * xn
        ) / (h * h * h)
    else:
        near = x < 0.5
        xn = x[near]
        invfac[near] = (
            32.0 * (5.0 - 18.0 * xn * xn + 15.0 * xn * xn * xn)
            / 15.0 / (h * h * h)
        )
        mid = ~far & ~near
        xm = x[mid]
        x3 = xm * xm * xm
        phi = -(
            1.0 - 320.0 * x3 + 720.0 * x3 * xm
            - 576.0 * x3 * xm * xm + 160.0 * x3 * xm * xm * xm
        ) / (15.0 * x3)
        invfac[mid] = phi / (h * h * h)
    return (u * invfac[:, None]).reshape(shape)
