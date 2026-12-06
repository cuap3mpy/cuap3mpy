"""FLRW background, leapfrog clocks and linear growth for comoving N-body.

Notation: ``E(a) = H(a)/H0``; ``Om0`` is the CDM+baryon density the
particles carry, ``Omega_m(a) = Om0 a^-3 / E^2``; ``Or`` photons plus
``Neff`` massless neutrinos; ``OmL`` the dark energy today, with
w(a) = w0 + wa (1 - a) (CPL; -1, 0 is Lambda); ' is d/dln a.

    E^2 = Om0 a^-3 + Or a^-4 + OmL a^(-3 (1 + w0 + wa)) e^(-3 wa (1 - a))

exactly the background CAMB and CLASS compute for this model (flat,
smooth dark energy, massless neutrinos).  For ``transfer = "eh98"``
Or = 0 and OmL is ``cfg.OmL`` (the fit has no radiation); for
"camb"/"class" Or follows from Tcmb and Neff and OmL = 1 - Om0 - Or, so
the transfer function, the expansion and the growth are one cosmology.

Growth is the N-body's own linear equation: only CDM+baryons cluster,
everything in E(a) sets the friction,

    D1'' + (2 + dlnE/dlna) D1' = 1.5 Omega_m(a) D1
    D2'' + (2 + dlnE/dlna) D2' = 1.5 Omega_m(a) (D2 - D1^2)

so back-scaling the z = 0 spectrum with D1 returns it at z = 0.  One RK4
integration from ``astart`` (deep in the radiation era, a_eq ~ 3e-4)
serves both ``growth_table`` (D, f for the time schedule) and
``lpt_growth`` (D1, D2, f1, f2 for 2LPT).  Matter+Lambda reduces it to
the former closed forms: dlnE/dlna = -1.5 Omega_m(a).

Usage:
    cosmo = Cosmology(cfg)     # Om0, OmL, w0, wa, h, a_init, H0,
                               # transfer, Tcmb, Neff

    kicks  = cosmo.da2dt_kick(alist)     # per-node kick dt
    drifts = cosmo.da2dt_drift(alist)    # per-interval drift dt
    pf     = cosmo.poisson_factor()
"""

import math

import cupy as cp
import numpy as np


ngrowth = 8193                  # growth_table log-a samples
nper = 256                      # growth RK4 steps per e-fold of a
astart = 1.0e-8                 # growth integration start
rho_crit_h2 = 2.77536627e11     # Msun/h per (Mpc/h)^3
amin = 1.0e-9                   # proper-time table a = amin .. 1,
nt = 65536                      # uniform in ln a
# SI constants for Omega_gamma (the values CAMB uses)
c_SI = 2.99792458e8             # m/s
G_SI = 6.6743e-11               # m^3 / (kg s^2)
sigma_SB = 5.670374419e-8       # W / (m^2 K^4)
Mpc_m = 3.085677581e22          # m


class Cosmology:
    """FLRW cosmology for comoving N-body.

    Variables:
        x : comoving position
        p = a^2 dx/dt : conjugate momentum

    Equations of motion stepping in a:
        dx/da = p / (a^3 H(a))     -> drift
        dp/da = -nabla(Phi) / (a H(a))  -> kick

    Poisson equation:
        nabla^2 Phi = 4 pi G (rho - rho_bar) / a

    With proper units (G, H0 set correctly), 4*pi*G*rho_bar
    automatically equals (3/2)*Om0*H0^2. The only cosmological
    modification to the Poisson source is division by a.

    E, H, Omega_m and proper_h0 take Python floats or NumPy arrays.
    """

    def __init__(self, cfg):
        self.Om0 = cfg.Om0
        self.OmL = cfg.OmL
        self.w0 = cfg.w0
        self.wa = cfg.wa
        self.h = cfg.h
        self.a = cfg.a_init
        self.H0 = cfg.H0

        self.Or = 0.0
        if cfg.transfer != "eh98":
            # Omega_gamma = (4 sigma_SB Tcmb^4 / c^3) / (3 H0^2 / 8 pi G);
            # each neutrino species adds 7/8 (4/11)^(4/3) of it.
            H0_SI = 1.0e5 * cfg.h / Mpc_m                    # 1/s
            Og = (4.0 * sigma_SB * cfg.Tcmb**4 / c_SI**3
                  / (3.0 * H0_SI**2 / (8.0 * math.pi * G_SI)))
            self.Or = Og * (
                1.0 + cfg.Neff * 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0))
            self.OmL = 1.0 - cfg.Om0 - self.Or

        # H0 t = int dlna / E: below amin E ~ a^-n with n = -dlnE/dlna,
        # so H0 t = 1 / (n E); above it a trapezoid on a ln a table.
        self.lna = np.linspace(math.log(amin), 0.0, nt)
        a = np.exp(self.lna)
        invE = 1.0 / self.E(a)
        t = np.empty(nt)
        t[0] = invE[0] / -self.dlnE_dlna(a[0])
        t[1:] = t[0] + np.cumsum(
            0.5 * (invE[:-1] + invE[1:]) * np.diff(self.lna))
        self.lnt = np.log(t)

    def dark_energy(self, a):
        """CPL dark-energy density over today's critical density."""
        return (self.OmL * a ** (-3.0 * (1.0 + self.w0 + self.wa))
                * np.exp(-3.0 * self.wa * (1.0 - a)))

    def E(self, a):
        """E(a) = H(a)/H0."""
        return np.sqrt(self.Om0 * a**-3 + self.Or * a**-4
                       + self.dark_energy(a))

    def dlnE_dlna(self, a):
        """Logarithmic slope of E(a); dark energy scales as
        a^(-3 (1 + w(a)))."""
        w = self.w0 + self.wa * (1.0 - a)
        return -(1.5 * self.Om0 * a**-3
                 + 2.0 * self.Or * a**-4
                 + 1.5 * (1.0 + w) * self.dark_energy(a)) / self.E(a) ** 2

    def H(self, a):
        """Hubble parameter H(a) in code units."""
        return self.H0 * self.E(a)

    def Omega_m(self, a):
        """CDM+baryon density parameter Omega_m(a)."""
        return self.Om0 * a**-3 / self.E(a) ** 2

    def proper_h0(self, a):
        """Return H0 times proper time through a."""
        return np.exp(np.interp(np.log(a), self.lna, self.lnt))

    def kick_halves(self, alist):
        """Return incoming and outgoing halves of every node kick."""
        a = np.asarray(alist, dtype=np.float64)
        mid = 0.5 * (a[:-1] + a[1:])
        lo = np.concatenate((a[:1], mid))
        hi = np.concatenate((mid, a[-1:]))
        a1 = 0.5 * (lo + a)
        a2 = 0.5 * (a + hi)
        return (a - lo) / (a1 * self.H(a1)), (hi - a) / (a2 * self.H(a2))

    def da2dt_kick(self, alist):
        """Kick dt per NODE (Quinn et al. 1997: dt = int da/(a H)).

        One da, two clocks — kicks use 1/(aH), drifts 1/(a**3 H) —
        because p = a**2 dx/dt.  Kicks live on nodes, drifts on
        intervals (leapfrog staggering): node k's kick covers its dual
        interval, neighboring midpoint to neighboring midpoint (clamped
        at the ends), integrated in two halves meeting AT the node —
        K/2 (DK)^{n-1} D K/2.  The two-piece quadrature matters: one
        midpoint evaluation per interval costs 8% more schedule steps
        at equal linear tolerance.
        """
        incoming, outgoing = self.kick_halves(alist)
        return incoming + outgoing

    def da2dt_drift(self, alist):
        """Drift dt per interval."""
        a = np.asarray(alist, dtype=np.float64)
        a_mid = 0.5 * (a[:-1] + a[1:])
        return (a[1:] - a[:-1]) / (a_mid**3 * self.H(a_mid))

    def poisson_factor(self):
        """Multiplicative factor on Poisson source: 1/a.

        With proper units: 4*pi*G*rho_bar/a = (3/2)*Om0*H0^2/a.
        Without units (G=1, H0=1): need manual correction.
        """
        return 1.0 / self.a

    @property
    def z(self):
        return 1.0 / self.a - 1.0

    def growth_table(self, a_init):
        """Return ``(a, D, f)`` CuPy arrays on a log grid ending at ``a = 1``,
        D normalized to 1 there and f = D1'/D1."""
        a_start = min(1.0e-6, a_init * 1.0e-3)
        lna = np.linspace(math.log(a_start), 0.0, ngrowth)
        state = self.growth(lna)
        D = state[:, 0] / state[-1, 0]
        f = state[:, 1] / state[:, 0]
        return cp.asarray(np.exp(lna)), cp.asarray(D), cp.asarray(f)

    def lpt_growth(self, a):
        """Return normalized ``(D1, D2, f1, f2)`` at scale factor ``a``."""
        state = self.growth(np.array([math.log(a), 0.0]))
        d1, v1, d2, v2 = state[0]
        d1_today = state[1, 0]
        return (
            d1 / d1_today,
            d2 / d1_today**2,
            v1 / d1,
            v2 / d2,
        )

    def growth(self, lnas):
        """RK4 states (D1, D1', D2, D2') at the increasing nodes ``lnas``.

        Start at ``astart`` with a_eq = Or/Om0: D1 the Meszaros growing
        mode a_eq + 1.5 a (exact for matter+radiation), D2 its radiation
        particular solution -1.5 a_eq a plus the matter one -3/7 D1^2;
        for eh98 (a_eq = 0) both are the matter-era modes exactly.
        """
        aeq = self.Or / self.Om0
        a = astart
        state = np.array([
            aeq + 1.5 * a,
            1.5 * a,
            -1.5 * aeq * a - 3.0 / 7.0 * (1.5 * a) ** 2,
            -1.5 * aeq * a - 6.0 / 7.0 * (1.5 * a) ** 2,
        ])
        lna = math.log(astart)
        out = np.empty((len(lnas), 4))
        for i in range(len(lnas)):
            n = max(1, math.ceil((lnas[i] - lna) * nper))
            h = (lnas[i] - lna) / n
            for j in range(n):
                k1 = self.growth_rhs(lna + j * h, state)
                k2 = self.growth_rhs(lna + (j + 0.5) * h, state + 0.5 * h * k1)
                k3 = self.growth_rhs(lna + (j + 0.5) * h, state + 0.5 * h * k2)
                k4 = self.growth_rhs(lna + (j + 1) * h, state + h * k3)
                state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            lna = lnas[i]
            out[i] = state
        return out

    def growth_rhs(self, lna, state):
        """d/dlna of (D1, D1', D2, D2')."""
        d1, v1, d2, v2 = state
        a = math.exp(lna)
        drag = 2.0 + self.dlnE_dlna(a)
        gravity = 1.5 * self.Omega_m(a)
        return np.array([
            v1,
            -drag * v1 + gravity * d1,
            v2,
            -drag * v2 + gravity * d2 - gravity * d1 * d1,
        ])
