"""Automatic cosmological timestep construction.

Nodes are uniform in ``a**beta``.  ``LinearClock`` and
``FormationClock`` jointly set the base ``n`` and ``beta``: growing-mode
power error stays below ``tolerance``, while the formation epoch receives
``steps_per_clock`` normal updates per dynamical time.

``CoreClock`` measures the softened equal-mass pair orbit in the earliest
resolved NFW core.  It keeps ``beta`` and acts only toward finer
resolution: when the base nodes do not supply ``steps_per_clock`` updates
per orbit, one deep rung is inserted.  The three clocks share one
numerical resolution target, not one physical timescale.

``TimeSchedule`` combines the clocks, constructs the kick/drift tables,
and maps patch coverage plus occupancy onto the deep particle tier.
Each snapshot redshift in ``cfg.zout`` is inserted as a root node (its
root interval splits in two, each refined as usual); there every particle
is at a_k and every level kicks, so the driver applies the incoming
halves, saves, then the outgoing halves (``half``).
Every particle takes the short-range force every ``m_normal`` nodes and
the root PM every ``m_root``; the deep tier takes the fine short-range
entries every node.  With the pair clock binding this gives every
particle 32 short-range updates per softened-pair orbit and the deep
tier 64.  A coarser base cadence is wrong: short-range force on the
root cadence (16 per orbit) lost 20-45% of the mass inside one
softening length at L100/L50 N512 eps 0.02 dx, while 32 matched the
eps 0.05 dx runs (2026-10-18).  Masses are ``Msun / h``, distances
``Mpc / h``, and wavenumbers ``h / Mpc``.

With the deep tier on, the band pairs (the whole short-range force of an
uncovered cell) are graded by one rule, omega(2 eps) dt <= 0.05, i.e. cell
occupancy against ``band_factor`` times ``deep_rho`` of the stride: fast
cells (uncovered, at or above it for 2 nodes) take them every node; slow
cells (below it for 4 nodes, no covered or fast cell among their 26
neighbours) every root node; the rest every normal node.  Slow is judged
at root nodes and a slow particle joins the fast tier only there.  On
L100/L50 eps 0.02 dx this gave the 2n and all-short-every-node core
masses at 1688 s / 2874 s (2026-10-20/21).
"""

import math

import cupy as cp
import numpy as np

from .cosmology import rho_crit_h2
from .linear_power import top_hat_window


delta_c = 1.686
Delta_vir = 200.0
nk = 8192
nmass = 1024

formation_particles = 256
steps_per_clock = 64.0
density_clock_eta = 0.10
tolerance = 1.5e-3
beta_bounds = (0.35, 1.30)

base_m = 2
m_mid = 2
m_root = 4
band_factor = 0.25      # x deep_rho: omega(2 eps) * dt = 0.05
r_cell_dx = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
h_tdyn = math.pi / math.sqrt(2.0 * Delta_vir)


def particle_mass(cfg):
    """Particle mass in Msun/h."""
    return rho_crit_h2 * cfg.Om0 * cfg.box_hmpc**3 / cfg.Np**3


def sigma_mass(Pk, mass, cfg):
    """Return the z=0 top-hat variance scale ``sigma(M)``."""
    mass = cp.atleast_1d(cp.asarray(mass, dtype=cp.float64))
    rho_m = rho_crit_h2 * Pk.Om0
    L = cfg.box_hmpc
    k = cp.logspace(
        math.log10(2.0 * cp.pi / L),
        math.log10(cp.pi * cfg.Np / L),
        nk,
    )
    R = (3.0 * mass / (4.0 * cp.pi * rho_m)) ** (1.0 / 3.0)
    W = top_hat_window(k[:, None] * R[None, :])
    integrand = (
        k[:, None] ** 3 * Pk(k)[:, None] * W**2
        / (2.0 * cp.pi**2)
    )
    sigma2 = cp.trapz(integrand, x=cp.log(k), axis=0)
    return cp.sqrt(sigma2)


def formation_activity(Pk, cosmo, cfg, particles):
    """Return scale factor and normalized formation activity."""
    sigma = sigma_mass(Pk, particles * particle_mass(cfg), cfg)[0]
    a, D, f = cosmo.growth_table(cosmo.a)
    nu = delta_c / (D * sigma)
    flux = f * nu * cp.exp(-0.5 * nu**2)
    flux = cp.where(a >= cosmo.a, flux, 0.0)
    return a, flux / cp.max(flux)


def beta_alist(n, beta, a_init):
    """Schedule nodes uniform in ``a**beta`` from ``a_init`` to 1."""
    s0 = a_init**beta
    alist = (s0 + np.linspace(0.0, 1.0, n + 1) * (1.0 - s0)) ** (1.0 / beta)
    alist[0] = a_init
    alist[-1] = 1.0
    return alist


def fine_density(n, beta, a_init, a):
    """Return fine updates per unit ``ln(a)`` at epoch a."""
    return n * beta * a**beta / (1.0 - a_init**beta)


class LinearClock:
    """Growing-mode power accuracy on the root cadence."""

    def __init__(self, cosmo):
        self.cosmo = cosmo
        self.a_init = cosmo.a
        grid, D, f = cosmo.growth_table(self.a_init)
        a0 = cp.asarray(self.a_init)
        self.D0 = float(cp.interp(a0, grid, D))
        f0 = float(cp.interp(a0, grid, f))
        self.p0 = self.a_init**2 * cosmo.E(self.a_init) * f0 * self.D0

    def power_error(self, alist, stride):
        """Return the signed final growing-mode power error."""
        cosmo = self.cosmo
        assert (len(alist) - 1) % stride == 0
        ak = np.asarray(alist[::stride]).tolist()
        dt_kicks = cosmo.da2dt_kick(alist[::stride]).tolist()
        dt_drifts = (
            cosmo.da2dt_drift(alist).reshape(-1, stride).sum(axis=1).tolist()
        )
        D = self.D0
        p = self.p0
        for i in range(len(dt_drifts)):
            p += 1.5 * cosmo.Om0 / ak[i] * cosmo.H0 * D * dt_kicks[i]
            D += dt_drifts[i] * cosmo.H0 * p
        p += 1.5 * cosmo.Om0 / ak[-1] * cosmo.H0 * D * dt_kicks[-1]
        return D**2 - 1.0

    def estimate_n(self, beta, stride):
        """Estimate the step count from leapfrog's quadratic error."""
        n_ref = 1000
        error = abs(self.power_error(
            beta_alist(n_ref, beta, self.a_init), stride))
        return n_ref * math.sqrt(error / tolerance)

    def required_n(self, beta, stride):
        """Return the smallest stride-aligned count passing tolerance."""
        n = stride * math.ceil(self.estimate_n(beta, stride) / stride)
        while abs(self.power_error(
                beta_alist(n, beta, self.a_init), stride)) > tolerance:
            n += stride
        return n


class FormationClock:
    """Formation epoch of the fixed resolved halo mass."""

    def __init__(self, cfg, cosmo, Pk):
        self.a_init = cosmo.a
        self.particles = formation_particles
        self.mass = formation_particles * particle_mass(cfg)
        alist, activity = formation_activity(
            Pk, cosmo, cfg, formation_particles)
        i = int(cp.argmax(activity))
        i_active = int(cp.argmax(alist >= cosmo.a))
        self.a = float(alist[i])
        # A peak at a_init means resolved halos already form before the
        # IC.  A peak at a = 1 is normal in coarse boxes: M_form lies above
        # the z = 0 nonlinear mass (~1e13 Msun/h), its formation still
        # rising today (L1000 N512: M_form 1.6e14, nu(a = 1) = 2.05).
        self.early = i == i_active

    def required_n(self, beta):
        """Return fine steps required at the formation epoch."""
        return steps_per_clock / self.updates(1, beta, 1)

    def updates(self, n, beta, stride):
        """Return normal updates per formation dynamical time."""
        return (
            fine_density(n, beta, self.a_init, self.a)
            * h_tdyn / stride)


class CoreClock:
    """Softened-pair orbit in the earliest resolved NFW core."""

    def __init__(self, cfg, cosmo, Pk):
        self.cfg = cfg
        self.cosmo = cosmo
        mmax = self.largest_halo_mass(Pk)
        self.particles = self.core_particles(mmax)
        alist, activity = formation_activity(
            Pk, cosmo, cfg, self.particles)
        i = int(cp.argmax(activity))
        self.a = float(alist[i])
        h = cfg.softening_h
        omega_h0 = math.sqrt(
            8.0 * cfg.Om0 / (math.pi * h**3 * self.a**3)
            * (cfg.N / cfg.Np) ** 3)
        self.ht = 2.0 * math.pi * cosmo.E(self.a) / omega_h0

    def largest_halo_mass(self, Pk):
        """Return the mass for which the box expects one halo."""
        cfg = self.cfg
        rho_m = rho_crit_h2 * Pk.Om0
        M_box = rho_m * cfg.box_hmpc**3
        mass = cp.logspace(
            math.log10(min(1.0e8, 1.0e-6 * M_box)),
            math.log10(M_box),
            nmass,
        )
        lnM = cp.log(mass)
        sigma = sigma_mass(Pk, mass, cfg)
        slope = cp.abs(cp.gradient(cp.log(sigma), lnM))
        nu = delta_c / sigma
        dn = (
            rho_m / mass
            * cp.sqrt(2.0 / cp.pi)
            * nu * cp.exp(-0.5 * nu**2)
            * slope
        )
        shell = 0.5 * (dn[:-1] + dn[1:]) * cp.diff(lnM)
        tail = cp.zeros_like(mass)
        tail[:-1] = cp.cumsum(shell[::-1])[::-1]
        i = cp.argmin(cp.abs(tail * cfg.box_hmpc**3 - 1.0))
        return float(mass[i])

    def core_particles(self, mmax):
        """Return the NFW count inside two softening lengths."""
        cfg = self.cfg
        rho_m = rho_crit_h2 * cfg.Om0
        mp = particle_mass(cfg)
        r200 = (
            3.0 * mmax / (4.0 * math.pi * Delta_vir * rho_m)
        ) ** (1.0 / 3.0)
        aperture = 2.0 * cfg.softening_dx * cfg.box_hmpc / cfg.N
        c = min(max(7.5 * (mmax / 1.0e12) ** -0.10, 3.0), 12.0)
        x = min(max(float(aperture / r200), 0.0), 1.0)
        y = c * x
        mu_x = math.log1p(y) - y / (1.0 + y)
        mu_c = math.log1p(c) - c / (1.0 + c)
        raw = mmax / mp * (mu_x / mu_c)
        return max(1, math.floor(raw))

    def required_n(self, beta):
        """Return fine steps required by the softened-pair orbit."""
        return steps_per_clock / self.updates(1, beta)

    def updates(self, n, beta):
        """Return deep updates per softened-pair orbit."""
        return fine_density(
            n, beta, self.cosmo.a, self.a) * self.ht

    def orbit_rho(self, alist, k, stride):
        """Overdensity where omega_dyn times one stride is eta."""
        if k + stride < len(alist):
            dt = self.cosmo.proper_h0(alist[k + stride]) \
                - self.cosmo.proper_h0(alist[k])
        else:
            dt = self.cosmo.proper_h0(alist[k]) \
                - self.cosmo.proper_h0(alist[k - stride])
        return (
            2.0 * density_clock_eta**2 * alist[k]**3
            / (self.cosmo.Om0 * dt**2))

    def deep_rho(self, alist, k, stride):
        """Return the density threshold for the two-epsilon orbit."""
        return (
            self.orbit_rho(alist, k, stride)
            * 2.0 * self.cfg.softening_dx / r_cell_dx)


def dilate(cells, N):
    """Mark every cell with a marked cell among its 26 periodic
    neighbours (flat (N**3,) uint8)."""
    out = cells.reshape(N, N, N).copy()
    for axis in range(3):
        out = out | cp.roll(out, -1, axis=axis) | cp.roll(out, 1, axis=axis)
    return out.reshape(N**3)


def combined_dts(slow_in, slow_out, fast_in, fast_out):
    """Return the four old/new-tier weights at one parent boundary."""
    return (
        slow_in + slow_out,
        fast_in + slow_out,
        slow_in + fast_out,
        fast_in + fast_out,
    )


class TimeSchedule:
    """Combine the three clocks into nodes and particle cadence state."""

    def __init__(self, cfg, cosmo, Pk):
        self.linear = LinearClock(cosmo)
        self.formation = FormationClock(cfg, cosmo, Pk)

        n_base, beta, n_form, n_root, base_error = self.solve_base()
        self.beta = beta
        self.core = CoreClock(cfg, cosmo, Pk)
        n_pair = self.core.required_n(beta)

        self.deep = n_pair > n_base
        self.m_normal = 1
        self.m_root = base_m
        self.nsteps = n_base
        if self.deep:
            self.m_normal = m_mid
            self.m_root = m_root
            self.nsteps = m_root * math.ceil(
                max(2 * n_base, n_pair) / m_root)

        self.alist = beta_alist(self.nsteps, beta, cosmo.a)
        root_error = abs(self.linear.power_error(
            self.alist, self.m_root))
        while root_error > tolerance:
            self.nsteps += self.m_root
            self.alist = beta_alist(self.nsteps, beta, cosmo.a)
            root_error = abs(self.linear.power_error(
                self.alist, self.m_root))

        # Snapshot redshifts become root nodes; outputs maps node -> z.
        for i in range(len(cfg.zout)):
            self.insert_root(1.0 / (1.0 + cfg.zout[i]))
        self.outputs = {}
        for i in range(len(cfg.zout)):
            a = 1.0 / (1.0 + cfg.zout[i])
            self.outputs[int(np.argmax(self.alist == a))] = cfg.zout[i]
        self.held = [0.0, 0.0, 0.0]

        formation_updates = self.formation.updates(
            self.nsteps, beta, self.m_normal)
        pair_updates = self.core.updates(self.nsteps, beta)
        dominant = "formation"
        if n_root >= n_form:
            dominant = "root_linear"
        if self.deep:
            dominant = "softened_pair"

        print(f"schedule n={self.nsteps} beta={beta:.4f} "
              f"dominant={dominant}", flush=True)
        rising = ""
        if self.formation.a == 1.0:
            rising = " (still rising at a = 1)"
        print(f"formation_particles={self.formation.particles} "
              f"M_form={self.formation.mass:.4e} Msun/h "
              f"a_form={self.formation.a:.5f}{rising} "
              f"normal_updates/t_dyn={formation_updates:.2f}", flush=True)
        if self.formation.early:
            print("WARNING formation activity peaks at a_init: resolved "
                  "halos form before the IC; start earlier", flush=True)
        print(f"base n={n_base} n_formation={n_form:.1f} "
              f"n_root={n_root:.1f} base_root_error={base_error:.3e}",
              flush=True)
        print(f"pair core_particles={self.core.particles} "
              f"a_pair={self.core.a:.5f} "
              f"H_Tpair={self.core.ht:.5e} n_pair={n_pair:.2f} "
              f"updates/orbit={pair_updates:.2f}", flush=True)
        pattern = "211"
        if self.deep:
            pattern = "422/421"
        print(f"ladder={pattern} normal_stride={self.m_normal} "
              f"root_stride={self.m_root} "
              f"root_power_error={root_error:.3e}", flush=True)

        self.dt_drifts = cosmo.da2dt_drift(self.alist)
        self.dt_deep = cosmo.da2dt_kick(self.alist)
        self.dt_normal = cosmo.da2dt_kick(self.alist[::self.m_normal])
        self.dt_root = cosmo.da2dt_kick(self.alist[::self.m_root])
        self.deep_in, self.deep_out = cosmo.kick_halves(self.alist)
        self.normal_in, self.normal_out = cosmo.kick_halves(
            self.alist[::self.m_normal])
        self.root_in, self.root_out = cosmo.kick_halves(
            self.alist[::self.m_root])

    def insert_root(self, a):
        """Make ``a`` a root node: the root interval holding it splits in
        two, each with ``m_root`` nodes uniform in a**beta like the rest."""
        m = self.m_root
        roots = self.alist[::m]
        j = int(np.argmax(roots > a)) - 1
        if roots[j] == a:
            return
        lo = roots[j]
        hi = roots[j + 1]
        s = np.linspace(0.0, 1.0, m + 1)
        left = (lo**self.beta + s * (a**self.beta - lo**self.beta)) \
            ** (1.0 / self.beta)
        right = (a**self.beta + s * (hi**self.beta - a**self.beta)) \
            ** (1.0 / self.beta)
        left[0] = lo
        left[-1] = a
        right[0] = a
        right[-1] = hi
        self.alist = np.concatenate((
            self.alist[:j * m], left, right[1:], self.alist[(j + 1) * m + 1:]))
        self.nsteps += m

    def half(self, k, part):
        """At output root node ``k`` keep one half of every level's kick:
        part 0 the incoming half (velocities reach a_k: the snapshot),
        part 1 the outgoing half.  Rewrites the node-k entries of the
        deep, normal and root tables, which every kick weight reads."""
        levels = (
            (self.deep_in, self.deep_out, self.dt_deep, k),
            (self.normal_in, self.normal_out, self.dt_normal,
             k // self.m_normal),
            (self.root_in, self.root_out, self.dt_root, k // self.m_root),
        )
        for i in range(3):
            kin, kout, dt, j = levels[i]
            if part == 0:
                self.held[i] = kout[j]
                kout[j] = 0.0
                dt[j] = kin[j]
            else:
                kin[j] = 0.0
                kout[j] = self.held[i]
                dt[j] = kout[j]

    def solve_base(self):
        """Return the base schedule passing formation and linear clocks."""
        linear = self.linear
        formation = self.formation
        a_init = linear.a_init
        best_beta = None
        best_mismatch = None
        for beta in np.linspace(beta_bounds[0], beta_bounds[1], 97):
            n_linear = linear.estimate_n(beta, base_m)
            n_form = formation.required_n(beta)
            mismatch = math.log(n_form / n_linear) ** 2
            if best_mismatch is None or mismatch < best_mismatch:
                best_mismatch = mismatch
                best_beta = beta

        beta_lo = max(beta_bounds[0], best_beta - 0.025)
        beta_hi = min(beta_bounds[1], best_beta + 0.025)
        best = None
        for beta in np.linspace(beta_lo, beta_hi, 101):
            n0 = max(
                base_m,
                base_m * round(formation.required_n(beta) / base_m))
            for n in (n0 - base_m, n0, n0 + base_m):
                if n <= 0:
                    continue
                error = abs(linear.power_error(
                    beta_alist(n, beta, a_init), base_m))
                achieved = formation.updates(n, beta, 1)
                score = (
                    math.log(error / tolerance) ** 2
                    + math.log(achieved / steps_per_clock) ** 2)
                candidate = (score, n, beta)
                if best is None or candidate < best:
                    best = candidate

        n0 = best[1]
        beta = best[2]
        n_form = formation.required_n(beta)
        n_root = linear.required_n(beta, base_m)
        n = base_m * math.ceil(max(n0, n_form, n_root) / base_m)
        error = abs(linear.power_error(
            beta_alist(n, beta, a_init), base_m))
        while error > tolerance:
            n += base_m
            error = abs(linear.power_error(
                beta_alist(n, beta, a_init), base_m))
        return n, beta, n_form, n_root, error

    def deep_target(self, P, route, k):
        """Patch cells whose estimated 2-eps orbit needs the deep tier."""
        threshold = self.core.deep_rho(
            self.alist, k, self.m_normal)
        count = threshold * (P.cfg.Np / P.cfg.N) ** 3
        target = route.plan.covered * (
            cp.diff(route.cells.offsets) >= count)
        return target, threshold

    def band_targets(self, P, route, k):
        """Fast cells, and at a root node slow cells, of the band pairs.

        The occupancy is counted once and dropped before the dilation,
        so at most one int32 and three byte cell arrays coexist."""
        unit = (P.cfg.Np / P.cfg.N) ** 3
        counts = cp.diff(route.cells.offsets)
        fast = (counts >= band_factor * unit * self.core.deep_rho(
            self.alist, k, self.m_normal)) & (route.plan.covered == 0)
        if k % self.m_root:
            return fast, None
        slow = counts < band_factor * unit * self.core.deep_rho(
            self.alist, k, self.m_root)
        del counts
        busy = dilate(
            ((route.plan.covered != 0) | fast).astype(cp.uint8),
            route.cells.N)
        slow &= busy == 0
        return fast, slow

    def update_tiers(self, P, route, k, deep, fast, slow):
        """At a normal node: encode the deep, fast and (root node only)
        slow tiers as ``old | (new << 1)``; returns rho_deep.  A slow
        particle joins the fast tier only at a root node."""
        deep_cells, rho_deep = self.deep_target(P, route, k)
        self.encode(deep, route, deep_cells)
        del deep_cells
        fast_cells, slow_cells = self.band_targets(P, route, k)
        if k % self.m_root == 0:
            self.encode(slow, route, slow_cells)
            self.encode(fast, route, fast_cells, block=slow >> 1)
        else:
            self.encode(fast, route, fast_cells, block=slow)
        return rho_deep

    def fast_dts(self, node):
        """Fast-minus-normal band weights at a normal node, on top of
        the normal kick every target receives there."""
        i = node // self.m_normal
        din = self.deep_in[node] - self.normal_in[i]
        dout = self.deep_out[node] - self.normal_out[i]
        return (0.0, din, dout, din + dout)

    def slow_dts(self, node):
        """Band weights at a normal node: root-interval halves for slow
        targets at a root node, nothing for them elsewhere."""
        i = node // self.m_normal
        if node % self.m_root:
            return (self.dt_normal[i], 0.0, 0.0, 0.0)
        j = node // self.m_root
        return combined_dts(
            self.normal_in[i], self.normal_out[i],
            self.root_in[j], self.root_out[j])

    def encode(self, tier, route, target, block=None):
        """Pack transition state ``old | (new << 1)`` (codes 0..3) into ``tier``."""
        new = target[route.cells.cid] != 0
        if block is not None:
            new &= block == 0
        tier &= 1
        tier |= new.astype(cp.uint8) << 1

    def commit(self, tier):
        """Advance ``old | (new << 1)`` to ``new`` for the next interval."""
        tier >>= 1

    def fine_transition_dts(self, node):
        """Normal versus deep weights at a normal-fine node."""
        i = node // self.m_normal
        return combined_dts(
            self.normal_in[i], self.normal_out[i],
            self.deep_in[node], self.deep_out[node])
