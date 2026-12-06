"""GPU linear matter power spectrum normalized by ``sigma8``.

``P(k) = A k^ns T(k)^2`` at z = 0, with ``T(k)`` the CDM+baryon transfer
function normalized to 1 on large scales and ``A`` fixed by ``sigma8``.
``cfg.transfer`` picks where T comes from:

    eh98    Eisenstein & Hu 1998 fit, evaluated on the GPU
    camb    CAMB table   } built once on the host, cached on disk,
    class   CLASS table  } interpolated in log k - log T on the GPU

The CAMB/CLASS table (``transfer_table``, bottom of this file) is the
z = 0 CDM+baryon transfer the N-body particles carry, flat with massless
neutrinos only (``cfg.Neff``) and CPL dark energy (``cfg.w0``,
``cfg.wa``), T = 1 at ``kmin``; it is built once on the
host and cached on disk, and camb/classy are imported only then.  CAMB
and CLASS T agree to 1.1e-3 in the BAO band (0.01-0.3 h/Mpc) and 4.7e-4
over k = 1-30 h/Mpc (2026-12-02, Om0 0.3, h 0.7); the gap is the two
codes', not the table sampling, which is converged on both sides.
Beyond ~50 h/Mpc their baryon physics differs: T differs by 0.8% at
k = 100 and 6% at 300, and CAMB's baryons cluster MORE than its CDM
there (b/c = 1.47 at k = 900, insensitive to AccuracyBoost) while CLASS
shows Jeans suppression.  Only the IC corner modes of boxes
L <~ 50 Mpc/h reach that range; prefer "class" for them.

Notation (Eisenstein & Hu 1998, ApJ 496, 605): Tc, Tb are the CDM and
baryon pieces blended ``fb * Tb + (1 - fb) * Tc``; ``s`` the sound
horizon at the drag epoch, ``keq``/``ksilk`` the equality and
Silk-damping scales, ``q = kmpc / (13.41 keq)`` the rescaled wavenumber,
``alpha_c/beta_c/alpha_b/beta_b/beta_node`` the fit's shape parameters.
Wavenumbers are ``h / Mpc`` and distances ``Mpc / h``; ``kmpc`` marks
the one place physical ``1 / Mpc`` enters.
"""

import math
import os

import cupy as cp
import numpy as np

from ..cache import cache_root


R8 = 8.0        # sigma8 aperture, Mpc/h
nk = 65536      # normalization integral samples
kmin = 1.0e-5   # CAMB/CLASS table range, h/Mpc (the sigma8 integral's);
kmax = 1.0e3    # beyond kmax T follows the table's last log slope
# Table recipe revision, spelled into the cache name: bump it whenever the
# content, sampling or precision settings of camb_table/class_table change.
revision = "v4"


def top_hat_window(x):
    x = cp.asarray(x, dtype=cp.float64)
    small = cp.abs(x) < 0.1
    series = 1.0 - x**2 / 10.0 + x**4 / 280.0 - x**6 / 15120.0
    safe_x = cp.where(small, 1.0, x)
    regular = (
        3.0 * (cp.sin(safe_x) - safe_x * cp.cos(safe_x)) / safe_x**3
    )
    return cp.where(small, series, regular)


def T0(q, L, C):
    """Pressureless transfer form ``L / (L + C q^2)`` (EH98 Eq. 19)."""
    return L / (L + C * q**2)


class LinearPower:
    """z=0 linear matter power spectrum for one cosmology.

    The constructor prepares T(k) (the Eisenstein--Hu fitting parameters,
    or the CAMB/CLASS table moved to the GPU) and runs the ``sigma8``
    normalization integral once.  Calling the instance evaluates ``P(k)``
    on a GPU grid; ``transfer`` exposes ``T(k)`` alone.
    """

    def __init__(self, cfg):
        self.sigma8 = cfg.sigma8
        self.ns = cfg.ns
        self.Om0 = cfg.Om0
        self.Ob0 = cfg.Ob0
        self.h = cfg.h
        self.Tcmb = cfg.Tcmb
        self.source = cfg.transfer
        if self.source == "eh98":
            self.set_transfer_parameters()
        else:
            k, T = transfer_table(cfg)
            self.k0 = float(k[0])
            self.lnk = cp.asarray(np.log(k))
            self.lnT = cp.asarray(np.log(T))
        self.A = self.sigma8_amplitude()

    def transfer(self, k):
        """Return the matter transfer function ``T(k)``."""
        if self.source == "eh98":
            return self.eh98_transfer(k)
        return self.table_transfer(k)

    def table_transfer(self, k):
        """CAMB/CLASS ``T(k)``: log-log interpolation of the table, 1 below
        its first k (k = 0 included), the last log slope beyond its end."""
        k = cp.asarray(k, dtype=cp.float64)
        lnk = cp.log(cp.maximum(k, self.k0))
        lnT = cp.interp(lnk, self.lnk, self.lnT)
        slope = (self.lnT[-1] - self.lnT[-2]) / (self.lnk[-1] - self.lnk[-2])
        tail = self.lnT[-1] + slope * (lnk - self.lnk[-1])
        return cp.exp(cp.where(lnk > self.lnk[-1], tail, lnT))

    def set_transfer_parameters(self):
        """Scale-independent Eisenstein--Hu fitting parameters."""
        theta = self.Tcmb / 2.7
        omh2 = self.Om0 * self.h**2
        obh2 = self.Ob0 * self.h**2

        zeq = 2.5e4 * omh2 * theta**-4
        b1 = 0.313 * omh2**-0.419 * (1.0 + 0.607 * omh2**0.674)
        b2 = 0.238 * omh2**0.223
        zd = (
            1291.0 * omh2**0.251 / (1.0 + 0.659 * omh2**0.828)
            * (1.0 + b1 * obh2**b2)
        )
        Rd = 31.5 * obh2 * theta**-4 * (1000.0 / (1.0 + zd))
        Req = 31.5 * obh2 * theta**-4 * (1000.0 / zeq)

        self.fb = self.Ob0 / self.Om0
        self.keq = 7.46e-2 * omh2 * theta**-2
        self.s = (
            2.0 / (3.0 * self.keq) * math.sqrt(6.0 / Req)
            * math.log(
                (math.sqrt(1.0 + Rd) + math.sqrt(Rd + Req))
                / (1.0 + math.sqrt(Req))
            )
        )
        self.ksilk = (
            1.6 * obh2**0.52 * omh2**0.73
            * (1.0 + (10.4 * omh2) ** -0.95)
        )

        a1 = (46.9 * omh2) ** 0.670 * (1.0 + (32.1 * omh2) ** -0.532)
        a2 = (12.0 * omh2) ** 0.424 * (1.0 + (45.0 * omh2) ** -0.582)
        self.alpha_c = a1**-self.fb * a2 ** (-self.fb**3)
        # b1, b2 reused, as in the paper (drag epoch Eq. 4; beta_c Eq. 12)
        b1 = 0.944 / (1.0 + (458.0 * omh2) ** -0.708)
        b2 = (0.395 * omh2) ** -0.0266
        self.beta_c = 1.0 / (1.0 + b1 * ((1.0 - self.fb) ** b2 - 1.0))

        y = zeq / (1.0 + zd)
        G = y * (
            -6.0 * math.sqrt(1.0 + y)
            + (2.0 + 3.0 * y)
            * math.log(
                (math.sqrt(1.0 + y) + 1.0)
                / (math.sqrt(1.0 + y) - 1.0)
            )
        )
        self.alpha_b = 2.07 * self.keq * self.s * (1.0 + Rd) ** -0.75 * G
        self.beta_node = 8.41 * omh2**0.435
        self.beta_b = (
            0.5 + self.fb
            + (3.0 - 2.0 * self.fb) * math.sqrt((17.2 * omh2) ** 2 + 1.0)
        )

    def eh98_transfer(self, k):
        """Return the Eisenstein--Hu matter transfer function ``T(k)``."""
        k = cp.asarray(k, dtype=cp.float64)
        positive = k > 0.0
        kmpc = cp.where(positive, k * self.h, 1.0)
        q = kmpc / (13.41 * self.keq)
        ks = kmpc * self.s
        Lbeta = cp.log(math.e + 1.8 * self.beta_c * q)
        L = cp.log(math.e + 1.8 * q)
        Ca = 14.2 / self.alpha_c + 386.0 / (1.0 + 69.9 * q**1.08)
        C = 14.2 + 386.0 / (1.0 + 69.9 * q**1.08)

        f = 1.0 / (1.0 + (ks / 5.4) ** 4)
        Tc = f * T0(q, Lbeta, C) + (1.0 - f) * T0(q, Lbeta, Ca)
        stilde = (
            self.s / (1.0 + (self.beta_node / ks) ** 3) ** (1.0 / 3.0)
        )
        Tb = cp.sinc(kmpc * stilde / cp.pi) * (
            T0(q, L, C) / (1.0 + (ks / 5.2) ** 2)
            + self.alpha_b / (1.0 + (self.beta_b / ks) ** 3)
            * cp.exp(-(kmpc / self.ksilk) ** 1.4)
        )
        T = self.fb * Tb + (1.0 - self.fb) * Tc
        return cp.where(positive, T, 1.0)

    def sigma8_amplitude(self):
        """Amplitude ``A`` so ``P(k) = A k**ns T(k)**2`` matches sigma8."""
        k = cp.logspace(-5.0, 3.0, nk)
        W = top_hat_window(k * R8)
        integrand = (
            k ** (self.ns + 3.0) * self.transfer(k)**2 * W**2
            / (2.0 * cp.pi**2)
        )
        sigma2 = cp.trapz(integrand, x=cp.log(k))
        return float(self.sigma8**2 / sigma2)

    def __call__(self, k):
        """Return the z=0 linear power spectrum on the input GPU grid."""
        return self.A * k**self.ns * self.transfer(k)**2


# ==============================================================
# CAMB / CLASS transfer table
# ==============================================================

def transfer_table(cfg):
    """(k, T) host arrays from ``cfg.transfer``, cached on disk.

    The file name spells every parameter the run depends on (ns and
    sigma8 do not enter T; OmL is the flat closure the Boltzmann code
    computes); delete the directory after upgrading CAMB or CLASS.
    Six significant digits name a parameter: two cosmologies closer than
    that share a table, a difference ~1e-6, below float32 dynamics.  The
    table is written under a per-process name and renamed into place, so
    concurrent jobs never read a half-written file.
    """
    name = (
        f"{cfg.transfer}{revision}_Om{cfg.Om0:g}_Ob{cfg.Ob0:g}_h{cfg.h:g}"
        f"_Tcmb{cfg.Tcmb:g}_Neff{cfg.Neff:g}_w0{cfg.w0:g}_wa{cfg.wa:g}"
        f"_k{kmin:g}-{kmax:g}.npz"
    )
    path = cache_root / "transfer" / name
    if not path.exists():
        if cfg.transfer == "camb":
            k, T = camb_table(cfg)
        else:
            k, T = class_table(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        building = path.parent / f"{path.stem}.building{os.getpid()}.npz"
        np.savez(building, k=k, T=T)
        building.replace(path)
    data = np.load(path)
    return data["k"], data["T"]


def camb_table(cfg):
    """CAMB z=0 CDM+baryon transfer (``Transfer_nonu``), T = 1 at kmin."""
    import camb

    pars = camb.set_params(
        H0=100.0 * cfg.h,
        ombh2=cfg.Ob0 * cfg.h**2,
        omch2=(cfg.Om0 - cfg.Ob0) * cfg.h**2,
        omk=0.0,
        TCMB=cfg.Tcmb,
        nnu=cfg.Neff,
        mnu=0.0,
        num_massive_neutrinos=0,
        ns=cfg.ns,
        # PPF crosses w = -1; at w0 = -1, wa = 0 T equals the Lambda run
        # bit for bit (camb 1.6.0, 2026-12-02)
        w=cfg.w0,
        wa=cfg.wa,
        dark_energy_model="ppf",
    )
    # kmax in 1/Mpc; 566 rows, 2.5 s on an M-series Mac.  high_precision
    # was already on in camb 1.6.0 and is set explicitly: off, CAMB/CLASS
    # widen from 1.0e-3 to 1.8e-3 in the BAO band and from 4.6e-4 to
    # 7.2e-4 over k = 1-30 h/Mpc.  Denser k_per_logint changes nothing.
    pars.set_matter_power(redshifts=[0.0], kmax=kmax * cfg.h, k_per_logint=50)
    pars.Transfer.high_precision = True
    results = camb.get_transfer_functions(pars)
    data = results.get_matter_transfer_data()
    k = data.transfer_data[camb.model.Transfer_kh - 1, :, 0]
    T = data.transfer_data[camb.model.Transfer_nonu - 1, :, 0]
    keep = (k >= kmin) & (k <= kmax)
    return k[keep], T[keep] / T[keep][0]


def class_table(cfg):
    """CLASS z=0 CDM+baryon transfer (density-weighted d_cdm, d_b, over
    k^2, synchronous gauge), T = 1 at kmin."""
    from classy import Class

    Oc0 = cfg.Om0 - cfg.Ob0
    boltzmann = Class()
    boltzmann.set({
        "output": "mTk",
        "h": cfg.h,
        "omega_b": cfg.Ob0 * cfg.h**2,
        "omega_cdm": Oc0 * cfg.h**2,
        "Omega_k": 0.0,
        # dark energy as a PPF fluid filling the flat closure; at w0 = -1,
        # wa = 0 T equals the Lambda run bit for bit (classy 3.4.4)
        "Omega_Lambda": 0.0,
        "w0_fld": cfg.w0,
        "wa_fld": cfg.wa,
        "use_ppf": "yes",
        "T_cmb": cfg.Tcmb,
        "N_ur": cfg.Neff,
        "N_ncdm": 0,
        "n_s": cfg.ns,
        "z_pk": 0.0,
        "P_k_max_h/Mpc": kmax,
        # 452 rows, 8.5 s on an M-series Mac; converged (pk 200 / bao 600,
        # 2006 rows, moves CLASS/CAMB by 1e-4).
        "k_per_decade_for_pk": 50,
        "k_per_decade_for_bao": 100,
    })
    boltzmann.compute()
    tk = boltzmann.get_transfer(z=0.0)
    boltzmann.struct_cleanup()

    k = tk["k (h/Mpc)"]
    T = (cfg.Ob0 * tk["d_b"] + Oc0 * tk["d_cdm"]) / cfg.Om0 / k**2
    keep = (k >= kmin) & (k <= kmax)
    return k[keep], T[keep] / T[keep][0]
