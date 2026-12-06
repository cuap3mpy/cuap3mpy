"""The two potential laws of the core residual, per block size.

A block of t^3 root cells solves on box = (t + 1) q fine nodes (half a
root cell of halo per side), like a patch one level down:

    F = D_q (S rho) - D_8 (S_f (c rho))

S is the fitted residual potential (``.fit``) on the fine lattice, S_f
the fluctuating part (1 - w) of the q8 law -- the patch child's own law
-- on the parent lattice (box/4 per side), c the fold of fine branch 1.
The gather ``..mesh.gather_kick_bcc18`` reads both.  The coefficients
are cached once; the spectra are cast per size at load.
"""

import cupy as cp
import numpy as np

from ..patch.kernel import PatchPotential, fold_symbol, potential_spectra
from .fit import cache_path, fit_coefficients, fluct, hat_potential, q, ratio


tlist = (1, 2, 4)              # block edges t, root cells


def load_kernel():
    """The fitted coefficients cast to each production block size."""
    path = cache_path()
    if not path.exists():
        coeff = fit_coefficients()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, coeff=coeff)
    with np.load(path, allow_pickle=False) as data:
        coeff = data["coeff"]

    kernels = {}
    for t in tlist:
        box = (t + 1) * q
        L = float(t + 1)
        S = cp.fft.rfftn(hat_potential(coeff, box), axes=(-3, -2, -1))
        S8 = cp.asarray(potential_spectra(int(4 * L), L))
        kernels[t] = PatchPotential(
            box=box, ratio=ratio,
            S=S.astype(cp.complex64),
            S1=(S8 * fluct(box)).astype(cp.complex64),
            c0=fold_symbol(box, 0, ratio),
            c1=fold_symbol(box, 1, ratio))
    return kernels
