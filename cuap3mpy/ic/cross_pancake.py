"""
Crossed Zel'dovich pancake IC — patch-boundary stress test.

Two pancakes collapsing along x and y form a filament at (L/2, L/2, z).
A bulk z-velocity streams particles through refined-patch z-boundaries
where the (x, y) density structure is non-trivial, so any force
discontinuity a short-range patch scheme introduces at its faces shows
up as a systematic kick.
"""

import cupy as cp


def init_crossed_pancake(P, amplitude_frac=0.04, growth_rate=5.0,
                         vz_bulk_frac=0.5, jitter_frac=0.5, seed=42):
    """Initialize two crossed Zel'dovich pancakes plus a bulk z flow.

    ``vz_bulk_frac`` sets the bulk z velocity as a fraction of box size per
    time unit (0.5 crosses the box in 2 time units); ``jitter_frac`` moves
    each particle by up to ``+-jitter_frac`` cells per axis (0 disables),
    seeded for reproducibility.
    """
    cfg = P.cfg
    L = cfg.box_size
    amplitude = amplitude_frac * L
    n = cfg.Np
    k_mode = 2 * cp.pi / L

    # Lagrangian grid (cell centers)
    centers = (cp.arange(n, dtype=cp.float64) + 0.5) * L / n
    grids = cp.meshgrid(centers, centers, centers, indexing="ij")
    qx = grids[0].ravel()
    qy = grids[1].ravel()
    qz = grids[2].ravel()

    # Optional random jitter to break lattice symmetry (suppresses moiré)
    if jitter_frac > 0.0:
        rng = cp.random.default_rng(seed)
        jitter = jitter_frac * L / n
        qx += rng.uniform(-jitter, jitter, size=qx.size)
        qy += rng.uniform(-jitter, jitter, size=qy.size)
        qz += rng.uniform(-jitter, jitter, size=qz.size)

    # Zel'dovich displacement: pancake along x + pancake along y
    px = (qx + amplitude * cp.sin(k_mode * qx)) % L
    py = (qy + amplitude * cp.sin(k_mode * qy)) % L
    pz = qz  # no z-displacement

    # Velocities
    vx = amplitude * k_mode * cp.sin(k_mode * qx) * growth_rate
    vy = amplitude * k_mode * cp.sin(k_mode * qy) * growth_rate
    vz = cp.full_like(qz, vz_bulk_frac * L)

    P.load(px, py, pz, vx, vy, vz)
