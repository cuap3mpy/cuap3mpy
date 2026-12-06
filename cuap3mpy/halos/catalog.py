"""The halo catalog: FoF groups with z = 0 spherical properties.

``HaloProperties(grouped, count, offsets, box, mp, eps)`` measures positions
already contiguous by halo.  ``HaloCatalog(positions, box, mp, eps)`` first
finds and groups the FoF members, then uses that same measurement.

Units: ``positions[3, n]`` float32 and ``box``/``eps`` (the force
softening) in Mpc/h, ``mp`` in Msun/h.  No velocities are taken or
used -- ``vmax`` is sqrt(G M(<r) / r) over member radii.  Everything is
measured over the group's OWN members: the 200c threshold is ~200/Om0
times the mean density while FoF(b = 0.2) bounds groups near ~180
times, so r200c sits well inside the group and only an
unbound-interloper tail is missed.

center: shrinking-sphere (Power et al. 2003) — iterate mean-of-members
inside a radius shrunk by ``shrink`` per round, frozen when fewer than
``n_floor`` members remain.  Coordinates are unwrapped to the group's
first member, so groups may straddle the periodic seam.

m200c, r200c: the outermost member radius where the enclosed density
``i mp / (4 pi / 3 r_i^3)`` still reaches ``200 rho_crit_h2``; halos
whose members never reach it get ``valid = False``.

vmax: max of ``sqrt(G M(<r) / r)`` over member radii beyond one
softening (the softened core is not Newtonian).

aperture_mass[k]: member mass within ``apertures[k] * eps``.
"""

import math

import cupy as cp
import cupyx

from ..core.cosmology import rho_crit_h2
from .fof import find_fof

G = 4.30091e-9          # Mpc (km/s)^2 / Msun
Delta = 200.0           # overdensity vs critical
apertures = (1.0, 2.0, 4.0, 8.0)
shrink = 0.75           # shrinking-sphere radius factor per round
n_floor = 32            # members below which a centre freezes


class HaloProperties:
    """Spherical properties of positions already contiguous by halo."""

    def __init__(self, positions, particle_count, offsets, box, mp, eps):
        self.particle_count = particle_count
        nh = self.n
        hid = cp.repeat(cp.arange(nh, dtype=cp.int32), particle_count)

        # Member coordinates unwrapped to the group's first member.
        ref = positions[:, offsets[:-1]].astype(cp.float64)
        rel = positions.astype(cp.float64) - ref[:, hid]
        rel -= box * cp.rint(rel / box)

        center = shrinking_sphere(
            rel, hid, particle_count.astype(cp.float64), nh, eps)
        self.center = (ref + center) % box

        d = cp.sqrt(
            (rel[0] - center[0][hid]) ** 2
            + (rel[1] - center[1][hid]) ** 2
            + (rel[2] - center[2][hid]) ** 2)
        order = cp.lexsort(cp.stack((d, hid.astype(cp.float64))))
        d = d[order]
        hid = hid[order]
        offset64 = offsets[:-1].astype(cp.int64)
        rank = cp.arange(hid.size) - offset64[hid]

        # Outermost member still enclosing Delta x critical.
        M = (rank + 1.0) * mp
        dense = M >= (
            4.0 * math.pi / 3.0 * Delta * rho_crit_h2) * d ** 3
        dense &= d > 0.0
        crossing = cp.full(nh, -1, dtype=cp.int64)
        cupyx.scatter_max(crossing, hid[dense], rank[dense])
        self.valid = crossing >= 0
        at = offset64 + cp.where(self.valid, crossing, 0)
        self.r200c = cp.where(self.valid, d[at], 0.0)
        self.m200c = cp.where(self.valid, (crossing + 1.0) * mp, 0.0)

        v2 = cp.zeros(nh, dtype=cp.float64)
        resolved = d > eps
        cupyx.scatter_max(v2, hid[resolved], (G * M / d)[resolved])
        self.vmax = cp.sqrt(v2)

        self.aperture_mass = cp.empty(
            (len(apertures), nh), dtype=cp.float64)
        for k in range(len(apertures)):
            inside = d < apertures[k] * eps
            self.aperture_mass[k] = mp * cp.bincount(
                hid[inside], minlength=nh)

    @property
    def n(self):
        return self.particle_count.size


class HaloCatalog:
    """FoF + spherical overdensity properties, eagerly computed."""

    def __init__(self, positions, box, mp, eps):
        self.box = box
        self.mp = mp
        self.eps = eps

        fof = find_fof(positions, box)
        self.members = fof.members
        self.offsets = fof.offsets
        self.particle_count = fof.particle_count
        grouped = positions[:, self.members]
        properties = HaloProperties(
            grouped, self.particle_count, self.offsets, box, mp, eps)
        self.center = properties.center
        self.m200c = properties.m200c
        self.r200c = properties.r200c
        self.vmax = properties.vmax
        self.aperture_mass = properties.aperture_mass
        self.valid = properties.valid

    @property
    def n(self):
        return self.particle_count.size


def shrinking_sphere(rel, hid, count, nh, eps):
    """Per-halo centre in the unwrapped frame.

    Start from the member mean and the largest member distance; each
    round keeps members inside the current radius, recentres on their
    mean, and shrinks the radius; a halo freezes when fewer than
    ``n_floor`` members remain or the radius reaches the softening.
    """
    center = cp.empty((3, nh), dtype=cp.float64)
    for c in range(3):
        center[c] = cp.bincount(hid, weights=rel[c], minlength=nh) / count

    d2 = ((rel[0] - center[0][hid]) ** 2
          + (rel[1] - center[1][hid]) ** 2
          + (rel[2] - center[2][hid]) ** 2)
    r2 = cp.zeros(nh, dtype=cp.float64)
    cupyx.scatter_max(r2, hid, d2)
    active = cp.ones(nh, dtype=cp.bool_)

    nround = max(1, math.ceil(
        math.log(max(float(cp.max(r2)), eps * eps) / (eps * eps))
        / (2.0 * math.log(1.0 / shrink))))
    for i in range(nround):
        if not bool(cp.any(active)):
            break
        inside = (d2 < r2[hid]) & active[hid]
        if not bool(cp.any(inside)):
            break
        n_in = cp.bincount(hid[inside], minlength=nh)
        move = active & (n_in >= n_floor)
        for c in range(3):
            mean = cp.bincount(
                hid[inside], weights=rel[c][inside], minlength=nh)
            center[c] = cp.where(
                move, mean / cp.maximum(n_in, 1), center[c])
        d2 = ((rel[0] - center[0][hid]) ** 2
              + (rel[1] - center[1][hid]) ** 2
              + (rel[2] - center[2][hid]) ** 2)
        active = move & (r2 > eps * eps)
        r2 = r2 * (shrink * shrink)
    return center
