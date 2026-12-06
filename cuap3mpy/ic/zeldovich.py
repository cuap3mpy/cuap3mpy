"""
Zel'dovich pancake initial conditions.

Single sine mode along x-axis.
Displacement and velocity computed from Lagrangian coordinate q.
"""

import cupy as cp


def init_zeldovich(P, amplitude_frac=0.04, growth_rate=5.0,
                   jitter=0.0, seed=42):
    """Initialize a Zel'dovich pancake on the Lagrangian cell-center grid.

    ``amplitude_frac`` scales the displacement by box size; ``growth_rate``
    scales the velocities.  ``jitter`` moves each particle within its cell
    by up to ``+-0.5 * jitter`` cells per axis, seeded for reproducibility
    (0 = perfect grid with its axis-aligned aliasing combs, 1 = full
    in-cell randomization at uniform mean density).
    """
    cfg = P.cfg
    amplitude = amplitude_frac * cfg.box_size
    n = cfg.Np
    k_mode = 2 * cp.pi / cfg.box_size
    cell = cfg.box_size / n

    # Lagrangian grid (cell centers)
    centers = (cp.arange(n, dtype=cp.float64) + 0.5) * cell
    grids = cp.meshgrid(centers, centers, centers, indexing="ij")
    q = grids[0].ravel()
    py = grids[1].ravel()
    pz = grids[2].ravel()

    # Optional in-cell jitter to break the regular lattice.
    if jitter > 0.0:
        rng = cp.random.default_rng(seed)
        N = n ** 3
        q = q + (rng.random(N) - 0.5) * jitter * cell
        py = (py + (rng.random(N) - 0.5) * jitter * cell) % cfg.box_size
        pz = (pz + (rng.random(N) - 0.5) * jitter * cell) % cfg.box_size

    # Zel'dovich displacement from Lagrangian coordinate q
    px = (q + amplitude * cp.sin(k_mode * q)) % cfg.box_size
    vx = amplitude * k_mode * cp.sin(k_mode * q) * growth_rate
    vy = cp.zeros_like(q)
    vz = cp.zeros_like(q)

    P.load(px, py, pz, vx, vy, vz)
