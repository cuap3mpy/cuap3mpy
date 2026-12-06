"""Simulation inputs shared by the production solver.

Cosmological runs always end at ``a = 1`` and obtain their power schedule
from the ``time_schedule`` package. Gravity owns its cache policy and location.
"""

import math
from dataclasses import dataclass


# ``eps`` is the nominal softening reported by comparison codes; the
# spline support h depends on the law (Gadget two-piece cubic spline
# matches AREPO; single_spline matches Abacus).
h_over_eps = {
    "gadget_spline": 2.8,
    "single_spline": 2.15517,
}


@dataclass
class Config:
    # --- Grid ---
    N: int = 512
    box_size: float = 500000.0

    # --- Units (CGS base) ---
    unit_length_in_cm: float = 3.08568e21          # 1 ckpc
    unit_mass_in_g: float = 1.98892e43             # 10^10 Msun
    unit_velocity_in_cm_per_s: float = 1.0e5       # 1 km/s

    # --- Cosmology ---
    cosmology: bool = True
    Om0: float = 0.3
    OmL: float = 0.7
    Ob0: float = 0.048
    h: float = 0.7
    sigma8: float = 0.8
    ns: float = 0.96
    a_init: float = 0.01
    Tcmb: float = 2.725       # K
    Neff: float = 3.044       # massless neutrino species (camb/class only)
    # Dark energy w(a) = w0 + wa (1 - a) (CPL); -1, 0 is Lambda.
    w0: float = -1.0
    wa: float = 0.0
    # Linear transfer function: "eh98" (Eisenstein--Hu fit), "camb" or
    # "class" (Boltzmann tables, built once and cached; core/linear_power.py).
    transfer: str = "eh98"

    # --- Particles ---
    Np: int = 512             # particles per dimension
    ids: bool = False         # carry persistent particle IDs across steps

    # --- Gravity ---
    softening_dx: float = 0.05               # nominal eps in root dx
    softening_law: str = "gadget_spline"
    # Both crossovers are 5090 economics, re-swept whenever the kernels
    # change speed (scripts/measure_core_crossover.py sweeps the core
    # one on saved snapshots).  The core crossover trades N^2
    # covered-pair work for linear mesh work.  BCC18 patch and core
    # (923f6b8), z = 0, one evaluation, mid + fine rung, ms, resident
    # N512 eps 0.02: L50 (200, 4000) 1515 -> (100, 1000) 1184, L100
    # 1183 -> 975.  The core crossover is sharp (L50 at trigger 100:
    # 250 / 500 / 1000 / 2000 give 1517 / 1265 / 1184 / 1244); the
    # trigger is flat over 75-150 (L100 best 75 at 957).
    patch_trigger_rho: float = 100.0          # patch crossover
    core_fft_threshold: float = 1000.0        # core crossover
    patch_batch: int = 384                    # patch FFT memory/performance

    # --- Velocity storage ---
    # Velocities are int32 fixed point: p = q * dv with quantum
    # dv = vmax * a / 2^31 (a = 1 without cosmology), so vmax bounds the
    # peculiar velocity per component.  CDM never approaches 1e4 km/s;
    # exotic models (exothermic SIDM, thermal relics) raise it.
    vmax: float = 1.0e4       # km/s

    # --- Time integration ---
    dt: float = 0.01          # non-cosmology fixed step
    t_final: float = -1.0

    # --- I/O ---
    output_every: int = 20    # progress line every this many nodes
    # Snapshot redshifts before the end (z > 0; a = 1 ends every run): each
    # a = 1/(1+z) becomes a root node (TimeSchedule.outputs).
    zout: tuple = ()

    # --- Derived: units ---
    @property
    def unit_time_in_s(self):
        return self.unit_length_in_cm / self.unit_velocity_in_cm_per_s

    @property
    def G(self):
        return (6.67430e-8
                * self.unit_mass_in_g * self.unit_time_in_s**2
                / self.unit_length_in_cm**3)

    @property
    def H0(self):
        return 100.0 * self.h * 1e5 / 3.08568e24 * self.unit_time_in_s

    @property
    def rho_crit(self):
        return 3.0 * self.H0**2 / (8.0 * math.pi * self.G)

    @property
    def box_hmpc(self):
        """Box size in Mpc/h."""
        return self.box_size * self.unit_length_in_cm / 3.08568e24 * self.h

    # --- Derived: grid & particles ---
    @property
    def dx(self):
        return self.box_size / self.N

    @property
    def softening_h(self):
        """Spline support in root cells dx."""
        return h_over_eps[self.softening_law] * self.softening_dx

    @property
    def mp(self):
        """Particle mass in code units."""
        if self.cosmology:
            return self.Om0 * self.rho_crit * self.box_size**3 / self.Np**3
        return self.box_size**3 / self.Np**3
