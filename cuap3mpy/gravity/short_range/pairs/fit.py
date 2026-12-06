"""Radial mean-residual pair table: the root phase mean and its radial part.

Notation: ``u`` is a pair displacement (source minus target) in root
cells dx, ``n = u/|u|`` its direction, ``h`` the spline support in dx.
The band pair force over ``[0, 1.5] dx`` is

    S(u) - mean(u)  ~  [S(r) + c0(r)] n,    c0(r) = -<mean(r n) . n>_n,

where S is the configured softened force and mean the root phase mean: the
TSC-autocorrelation contraction of the production root operator's
impulse response over the two-by-two interlaced block.  The BCC18 root
kernel carries its own cubic-harmonic correction, so the mean is
isotropic: its non-radial part stays below 1.6e-4 of 1/r^2 (largest
near 1.1 dx), and the table keeps the direction average alone.  S is
evaluated analytically in the pair kernel (the table carries its law
and h); the table stores only c0, which is smooth on the mesh scale.
The q8 table is the band table rescaled to the child mesh (rows times
16 over a quarter of the range), with the same analytic S.

Build-time NumPy averages in float64 over fixed directions, then saves
float32 rows under a cache name that spells the geometry, root-kernel
revision, and table version (not the softening: S is not in the table).
"""

import math
from dataclasses import dataclass
from ....cache import cache_root

import cupy as cp
import numpy as np

from ....core.config import h_over_eps
from ...reference import softened_force
from ...root_pm import root_impulse
from ...root_pm.potential import revision

# The core delta table below carries the softened force itself, which is
# only h wide, so its radial step sets the accuracy there: 320 rows over
# [0, 1.5] put 1.7e-3 on r ~ h, 1280 rows 4.4e-5 to 1.1e-4 (measured
# when the band table still carried S; the error is the radial sampling
# of S alone, so it does not depend on the root operator).
nr = 1280
# The band table holds only -mean (S is analytic), a function smooth on
# the mesh scale, so 160 radii over [0, 1.5] suffice (on the PCS mesh,
# 160 radii over [0, 2] gave a two-body maximum of 1.76e-4 at 2 dx,
# mesh-limited, and 1e-7 inside 0.4 dx, at the same pair-kernel time;
# scripts/pair_split_ab.py in the pcs worktree, 2026-11-21).  The q8
# table shares these rows.
nr_band = 160
Nmean = 64              # root mesh the phase mean is sampled on
pair_cutoff_dx = 1.5
q8_cutoff_dx = pair_cutoff_dx / 4      # the band range on the child mesh
mesh_eps = 0.07                        # fixed smooth q32 core split, dx
mesh_law = "gadget_spline"
mesh_h = h_over_eps[mesh_law] * mesh_eps

# Analytic softened force added to c0 by the pair kernel, by index:
# 0 none, 1 Gadget spline, 2 single spline (``reference.softened_force``).
analytic_law = ("none", "gadget_spline", "single_spline")


@dataclass
class ResidualPairTable:
    coeff: cp.ndarray           # (nr,) float32, c0 per radius row
    r_min_dx: float
    r_max_dx: float
    nr: int
    s_law: int                  # analytic S added to c0, analytic_law index
    s_h: float                  # its spline support h, dx

    @property
    def dr_inv_dx(self):
        return (self.nr - 1) / (self.r_max_dx - self.r_min_dx)


def load_table(cfg):
    """The cached band table, built and saved on first use, with the
    configured softened force as its analytic part."""
    path = cache_path()
    if not path.exists():
        coeff = fit(root_mean(pair_cutoff_dx + 0.125))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, coeff=coeff)
    with np.load(path, allow_pickle=False) as data:
        coeff = cp.asarray(data["coeff"])
    return ResidualPairTable(
        coeff=coeff,
        r_min_dx=0.0,
        r_max_dx=pair_cutoff_dx,
        nr=nr_band,
        s_law=analytic_law.index(cfg.softening_law),
        s_h=cfg.softening_h,
    )


def q8_table(band):
    """The q = 8 child's pair table, derived from the band table — no
    second fit.

    The child mesh is the exact root operator scaled by 4 (spacing
    1/8 vs 1/2), so ``mean_child(r) = 16 mean_root(4r)``.  The band
    table holds ``B(r) = -mean_root(r)`` with S analytic, so

        D(r) = S(r) - mean_child(r) = S(r) + 16 B(4r):

    the table is the band table rescaled, and S is the same analytic
    part as on the band route.  This is the refund routed pairs add for
    covered pairs inside the patch handoff (``forces/patch_pp_gravity``).
    """
    # Row k sits at r = k (q8_cutoff_dx / (nr_band - 1)), i.e. 4r on band
    # row k: the coefficients are the band rows times 16, no interpolation.
    return ResidualPairTable(
        coeff=16.0 * band.coeff,
        r_min_dx=0.0,
        r_max_dx=q8_cutoff_dx,
        nr=band.nr,
        s_law=band.s_law,
        s_h=band.s_h,
    )


def softening_delta_table(cfg):
    """Physical softening minus the fixed smooth q32 core split."""
    h = cfg.softening_h
    rmax = max(h, mesh_h)
    radii = np.linspace(0.0, rmax, nr)
    U = np.zeros((nr, 3), dtype=np.float64)
    U[:, 0] = radii
    coeff = (softened_force(U, h, cfg.softening_law)[:, 0]
             - softened_force(U, mesh_h, mesh_law)[:, 0]).astype(np.float32)
    return ResidualPairTable(
        coeff=cp.asarray(coeff),
        r_min_dx=0.0,
        r_max_dx=rmax,
        nr=nr,
        s_law=0,
        s_h=0.0,
    )


# ==============================================================
# Analytic phase mean of the BCC18 root mesh operator
# ==============================================================

def tsc_autocorr(s):
    """One-dimensional TSC autocorrelation (the centered M6 spline)."""
    a = np.abs(np.asarray(s, dtype=np.float64))
    out = np.zeros_like(a)
    mask = a < 3.0
    out[mask] = (3.0 - a[mask]) ** 5
    mask = a < 2.0
    out[mask] -= 6.0 * (2.0 - a[mask]) ** 5
    mask = a < 1.0
    out[mask] += 15.0 * (1.0 - a[mask]) ** 5
    return out / 120.0


class PhaseMean:
    """Phase-mean force of one root block at off-lattice displacements.

    ``same``, ``plus``, ``minus`` are impulse responses read on the two
    interlaced sublattices of the root's fine lattice (2 nodes per dx),
    cut to signed cubes of half-width ``radius`` nodes, shape
    (2 radius + 1)^3 x 3 with table indices (z, y, x).  A pair's phase
    mean is each channel contracted against the TSC autocorrelation
    centred on the pair's node coordinate, the four channels averaged.
    """

    def __init__(self, same, plus, minus):
        self.radius = (same.shape[0] - 1) // 2
        self.same = same
        self.plus = plus
        self.minus = minus

    def stencil(self, c):
        """Six-node TSC-autocorrelation stencil along one axis around
        node coordinates ``c`` (m,): table indices and weights, both
        (m, 6); nodes outside the cube weigh zero."""
        width = 2 * self.radius + 1
        lo = np.floor(c).astype(np.int64) - 2
        nodes = lo[:, None] + np.arange(6)
        w = tsc_autocorr(nodes - c[:, None])
        i = nodes + self.radius
        inside = (i >= 0) & (i < width)
        return np.clip(i, 0, width - 1), np.where(inside, w, 0.0)

    def channel(self, u, table, target_shift, source_shift):
        """One channel's phase mean at displacements ``u`` (m, 3) dx.

        The table index is target node minus source node, so the
        stencil centre is ``-2 u - (target_shift - source_shift)``
        in nodes."""
        centre = -2.0 * u - (target_shift - source_shift)
        ix, wx = self.stencil(centre[:, 0])
        iy, wy = self.stencil(centre[:, 1])
        iz, wz = self.stencil(centre[:, 2])
        weights = (wz[:, :, None, None] * wy[:, None, :, None]
                   * wx[:, None, None, :])
        values = table[iz[:, :, None, None],
                       iy[:, None, :, None],
                       ix[:, None, None, :]]
        return np.sum(weights[..., None] * values, axis=(1, 2, 3))

    def force(self, u):
        """Phase-mean force of the full two-by-two block, (m, 3)."""
        u = np.asarray(u, dtype=np.float64).reshape(-1, 3)
        same0 = self.channel(u, self.same, 0.0, 0.0)
        minus = self.channel(u, self.minus, 0.0, 0.5)
        plus = self.channel(u, self.plus, 0.5, 0.0)
        same1 = self.channel(u, self.same, 0.5, 0.5)
        return 0.25 * (same0 + minus + plus + same1)


def root_mean(rmax_dx):
    """The production root block's phase mean, valid to ``rmax_dx``."""
    radius = math.ceil(2.0 * rmax_dx) + 4
    idx = cp.arange(-radius, radius + 1) % (2 * Nmean)
    fields = cp.asnumpy(root_impulse(Nmean, float(Nmean))[
        :, :, idx[:, None, None], idx[None, :, None], idx[None, None, :]])
    fields = fields.transpose(0, 2, 3, 4, 1)
    return PhaseMean(fields[0], fields[1], fields[2])


# ==============================================================
# Radial average over directions
# ==============================================================

def directions():
    """Even half of a Fibonacci-192 sphere; odd directions are holdout."""
    total = 192
    i = np.arange(total, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / total
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    rho = np.sqrt(1.0 - z * z)
    return np.stack(
        (rho * np.cos(phi), rho * np.sin(phi), z), axis=1)[::2]


def fit(mean):
    """c0(r) = -<mean(r n) . n> over the fit directions, (nr_band,)
    float32 (the softened force S is the pair kernel's analytic part)."""
    dirs = directions()
    radii = np.linspace(0.0, pair_cutoff_dx, nr_band, dtype=np.float64)
    points = (radii[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    M = mean.force(points).reshape(nr_band, len(dirs), 3)
    radial = np.sum(M * dirs[None, :, :], axis=2)
    return (-np.mean(radial, axis=1)).astype(np.float32)


# ==============================================================
# Cache
# ==============================================================

def tag_float(value):
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def cache_path():
    # Cache identity: fit geometry + the revision of the root kernel the
    # mean is sampled from.  The table holds -mean only, so it does not
    # depend on the softening.
    name = (
        "pairs_mean_"
        f"meanN{Nmean}_"
        f"rmin{tag_float(0.0)}_"
        f"rmax{tag_float(pair_cutoff_dx)}_"
        f"nr{nr_band}_"
        f"root{revision.replace('_', '-')}_radial_minusmean_v1.npz"
    )
    return cache_root / "radial_pairs" / name
