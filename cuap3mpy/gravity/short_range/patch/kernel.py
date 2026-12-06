"""The symbols of the patch residual, built and cached per size.

A patch adds, on its local-periodic universe of ``L = size + 2 pad``
root cells, the BCC18 force of the child potential minus that of the
parent potential:

    F = D_q (S rho) - D_1 (S_1 (c rho))

S is the child mesh's potential law (fine lattice, spacing 1/q), S_1
the root's own law on the root lattice (spacing 1/2 root cell), c the
fold of the refinement mask that turns the fine branch-1 deposit into
exactly the root lattices' TSC deposit, D_q / D_1 the BCC18 gathers at
the two spacings.  The parent term is what root PM already gave these
sources (on the local universe).  By the B-spline refinement identity
(coarse TSC = mask-weighted fine TSC), subtracting it at the particles
with the root's own gather is exact, so the telescope costs two fine
iFFTs and two root-sized ones.  A least-squares potential of the
parent force lifted to the fine lattice (``D+ C R c``, the archived
design) would instead leave (I - D D+) of it: a box-scale error of
~5e-5 of the 1-dx force at every separation (2026-12-01).

Each law is ONE kernel read on two interleaved sublattices: the
channels (same, plus, minus) along axis 0 are the in-lattice read, the
+half-spacing read, and its parity mirror.  The two root sublattices
sit at fine offsets -3 and -1 (2 fine cells apart = the root interlace
shift; phase set by the TSC deposit convention); ``fold_symbol`` states
the rule for any refinement ratio (the streaming tile PM is the same
telescope at ratio 2, its parent deposited directly on the 2 dx mesh).

S and S_1 are impulse responses of the production root operator at
their respective spacings.  Tables are cached per size under
``$CUAP3MPY_CACHE/adaptive_q8``, keyed by the root-kernel revision.
"""

from dataclasses import dataclass
from ....cache import cache_root

import cupy as cp
import numpy as np

from ...root_pm import potential_impulse
from ...root_pm.potential import revision
from .plan import pad, q


def refine_mask(ratio):
    """The refinement mask of the quadratic B-spline (box*box*box)
    dilated by ``ratio``: 10 taps at ratio 4, [1, 3, 3, 1]/4 at 2."""
    box = np.ones(ratio)
    return np.convolve(np.convolve(box, box), box) / ratio ** 2


@dataclass
class PatchPotential:
    """Child and parent potential laws for one patch size."""
    box: int            # fine nodes per side, (size + 2 pad) q
    ratio: int          # child nodes per parent node
    S: cp.ndarray       # child potential spectra, (3 ch, box, box, box//2+1)
    S1: cp.ndarray      # parent potential spectra, (3 ch, bh, bh, bh//2+1)
    c0: cp.ndarray      # fold symbols per root sublattice, (box,)
    c1: cp.ndarray


def load_kernel(size):
    """The residual's laws for one size, built and saved on first use."""
    box = (size + 2 * pad) * q
    L = float(size + 2 * pad)
    path = cache_path(size)
    if not path.exists():
        # The child is the production root operator shrunk by four:
        # dx = 1/4, spline h = 0.35 in root-cell units; the parent keeps
        # dx = 1 and spline h = 1.4.
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, child=potential_spectra(int(4 * L), L),
                 root=potential_spectra(int(L), L))
    with np.load(path, allow_pickle=False) as data:
        S = cp.asarray(data["child"])
        S1 = cp.asarray(data["root"])
    return PatchPotential(box=box, ratio=4, S=S, S1=S1,
                          c0=fold_symbol(box, 0, 4),
                          c1=fold_symbol(box, 1, 4))


def potential_spectra(N, L):
    """Host complex64 rFFT of the root (same, plus, minus) potential
    impulse at dx = L/N."""
    spectra = cp.fft.rfftn(potential_impulse(N, L), axes=(-3, -2, -1))
    return cp.asnumpy(spectra).astype(np.complex64, copy=False)


def fold_symbol(n, phase, ratio):
    """``c(k) = sum_j mask_j e^{2 pi i k (j + offset) / n}`` on the n
    fine modes (device complex64): the weight of the alias sum that
    folds the fine spectrum onto the root sublattice of interlace
    ``phase``, which sits at fine offset ``1 - ratio`` (phase 0) or
    ``1 - ratio/2`` (phase 1): -3 and -1 at ratio 4, -1 and 0 at ratio
    2.  The lift symbol ``C = conj(c(kz) c(ky) c(kx))`` is formed per
    mode inside the kernels, never tabulated."""
    mask = refine_mask(ratio)
    offset = 1 - ratio // (1 + phase)
    k = np.arange(n)
    c = np.zeros(n, dtype=np.complex128)
    for j in range(len(mask)):
        c += mask[j] * np.exp(2j * np.pi * k * (j + offset) / n)
    return cp.asarray(c.astype(np.complex64))


def cache_path(size):
    name = (
        f"local_periodic_q{q}_size{size}_pad{pad}_"
        f"root{revision.replace('_', '-')}_scalar-coarse-v1.npz"
    )
    return cache_root / "adaptive_q8" / name
