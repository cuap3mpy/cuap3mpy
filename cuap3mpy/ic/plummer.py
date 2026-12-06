"""
Plummer sphere initial conditions.

Particles sampled from Plummer density profile.
Supports zero velocity (force test) and equilibrium velocity (stability test).

Analytic profiles:
    rho(r) = (3M / 4pi a^3) * (1 + r^2/a^2)^(-5/2)
    phi(r) = -GM / sqrt(r^2 + a^2)
    g(r)   = -GM r / (r^2 + a^2)^(3/2)

Equilibrium DF (isotropic):
    f(E) = (24 sqrt(2)) / (7 pi^3) * (a^2 / (GM)^5) * (-E)^(7/2)
"""

import cupy as cp


def init_plummer(P, scale_radius=None, center=None, equilibrium=False):
    """Sample a Plummer sphere into ``P``.

    ``scale_radius`` defaults to ``box_size / 20`` and ``center`` to the box
    center.  ``equilibrium`` picks DF velocities instead of zero (free fall).
    """
    cfg = P.cfg

    if scale_radius is None:
        scale_radius = cfg.box_size / 20.0
    if center is None:
        center = (cfg.box_size / 2, cfg.box_size / 2, cfg.box_size / 2)

    a = scale_radius
    cx, cy, cz = center
    n = cfg.Np**3

    # Sample radii from Plummer CDF: M(<r)/M = r^3 / (r^2 + a^2)^(3/2)
    # Inversion: r = a / sqrt(u^(-2/3) - 1)
    u = cp.random.uniform(1e-10, 1.0, size=n, dtype=cp.float64)
    r = a / cp.sqrt(u ** (-2.0 / 3.0) - 1.0)

    # Truncate at half box to avoid periodic image issues
    r_max = cfg.box_size / 2.0 * 0.9
    r = cp.minimum(r, r_max)

    ux, uy, uz = isotropic_directions(n)
    box = cfg.box_size
    px = (cx + r * ux) % box
    py = (cy + r * uy) % box
    pz = (cz + r * uz) % box

    # Velocities
    if equilibrium:
        vx, vy, vz = sample_equilibrium_velocities(r, a, cfg)
    else:
        vx = cp.zeros(n, dtype=cp.float64)
        vy = cp.zeros(n, dtype=cp.float64)
        vz = cp.zeros(n, dtype=cp.float64)

    P.load(px, py, pz, vx, vy, vz)


def isotropic_directions(n):
    """Return the components of ``n`` uniform random unit vectors."""
    cos_theta = cp.random.uniform(-1.0, 1.0, size=n, dtype=cp.float64)
    sin_theta = cp.sqrt(1.0 - cos_theta ** 2)
    phi = cp.random.uniform(0.0, 2.0 * cp.pi, size=n, dtype=cp.float64)
    return sin_theta * cp.cos(phi), sin_theta * cp.sin(phi), cos_theta


def sample_equilibrium_velocities(r, a, cfg):
    """Sample speeds from the Plummer DF by rejection sampling.

    Aarseth, Henon & Wielen (1974): draw q = v / v_esc from
    g(q) = q^2 (1 - q^2)^(7/2), whose maximum sits at q = sqrt(2/9),
    then assign an isotropic direction.
    """
    G = cfg.G
    M_total = cfg.mp * cfg.Np**3
    n = len(r)

    # Escape velocity at each radius
    v_esc = cp.sqrt(2.0 * G * M_total / cp.sqrt(r ** 2 + a ** 2))

    # Rejection sampling for q = v / v_esc: redraw rejected lanes in place.
    # g(q) = q^2 * (1 - q^2)^(7/2), max at q = sqrt(2/9)
    g_max = (2.0 / 9.0) * (7.0 / 9.0) ** 3.5  # approx 0.0920

    def redraw(old, high, rejected):
        trial = cp.random.uniform(0.0, high, size=n, dtype=cp.float64)
        return cp.where(rejected, trial, old)

    q = cp.random.uniform(0.0, 1.0, size=n, dtype=cp.float64)
    height = cp.random.uniform(0.0, g_max, size=n, dtype=cp.float64)
    rejected = height >= q ** 2 * (1.0 - q ** 2) ** 3.5
    while bool(rejected.any()):
        q = redraw(q, 1.0, rejected)
        height = redraw(height, g_max, rejected)
        rejected = height >= q ** 2 * (1.0 - q ** 2) ** 3.5

    v = q * v_esc
    ux, uy, uz = isotropic_directions(n)
    return v * ux, v * uy, v * uz
