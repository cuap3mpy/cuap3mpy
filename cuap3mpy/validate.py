"""One-command static validation of every force path, fully gated.

    python -m cuap3mpy.validate [gadget_spline|single_spline] [eps/dx]

Five sections, ordered from pure math to the full production chain;
every section has a hard failure condition, so a clean exit means the
whole static force stack is green.

    A  table-fit holdout    radial table + analytic S vs the fit target on
                            4512 held-out points     (worst RMS < 1e-3)
    B  kernel mirror        production CUDA pair kick vs a host mirror
                            of the table  (error / Newton 1/r^2 < 2e-5)
    C  routing sweep        pm/band/q8/core error report over radii;
                            every pairs launch is fired alone first and
                            gated on momentum conservation (a two-body
                            kick must be antisymmetric to one velocity
                            quantum under stochastic rounding)
    D  patch telescope      scaled-copy and telescope errors of the
                            patch operator     (RMS < 1e-5 and < 2e-5)
    E  phase mean response  BCC18 PM + table over 6^3 sub-cell phases;
                            the phase-coherent mean error that would
                            accumulate in dynamics (mean RMS < 1e-3)

Section C forces the plan (a two-particle pair cannot trigger the
planner): one 8^3 patch containing the pair, and for the core row both
particle cells are force-selected (mask 2).  Forces are read through
the kick interface with v = 0 and dt = 1.  The core column also
reports the pair-frame error split: the signed radial mean (bias --
the component that accumulates in halo cores) and its scatter.

Section D puts a size-8 patch in a local periodic box L=16: its
parent has dx=1 and N=16; its child has dx=1/4 and N=64.  A second
N=64 box with L=64 evaluates the unscaled root operator at 4r on
identical grid phases, separating the scaled-copy error, the
telescope truncation, and the physical PM error.
"""

import math
import sys
import time

import cupy as cp
import numpy as np

from .core import Config, Particles
from .forces import PMGravity
from .gravity.reference import (
    h_over_eps, sample_periodic_ewald, softened_force)
from .gravity.root_pm import (
    PotentialSolver, allocate_grid, deposit_tsc, gather_kick_bcc18)
from .gravity.short_range.cell_list import (
    build_cell_list, build_subcell_list)
from .gravity.short_range.core import CoreSolver
from .gravity.short_range.core.fit import q as core_q
from .gravity.short_range.pairs import (
    PairSolver, load_table, q8_table, softening_delta_table)
from .gravity.short_range.pairs.fit import analytic_law, root_mean
from .gravity.short_range.patch import PatchSolver
from .gravity.short_range.patch.plan import PatchPlan, sizes


# ----------------------------------------------------------- helpers

def fibonacci_directions(n, parity):
    total = 2 * n
    i = np.arange(parity, total, 2, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / total
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    radius = np.sqrt(1.0 - z * z)
    return np.stack((radius * np.cos(phi), radius * np.sin(phi), z), axis=1)


def fibonacci_sphere(n):
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    radius = np.sqrt(1.0 - z * z)
    return np.stack((radius * np.cos(phi), radius * np.sin(phi), z), axis=1)


def table_force(u, table, coeff):
    """Host mirror of ``radial_force_local`` over rows of displacements."""
    u = np.asarray(u, dtype=np.float64).reshape(-1, 3)
    r = np.sqrt(np.sum(u * u, axis=1))
    q = (r - table.r_min_dx) * table.dr_inv_dx
    ir = np.floor(q).astype(np.int64)
    ir = np.minimum(np.maximum(ir, 0), table.nr - 2)
    t = np.minimum(np.maximum(q - ir, 0.0), 1.0)
    c0 = coeff[ir] + t * (coeff[ir + 1] - coeff[ir])
    out = c0[:, None] * (u / r[:, None])
    if table.s_law != 0:
        out += softened_force(u, table.s_h, analytic_law[table.s_law])
    return out


def forced_plan(center, N, size=8):
    """One size-8 patch centered on the pair; covered = its cube."""
    origin = np.floor(center).astype(np.int64) - size // 2
    covered = cp.zeros((N, N, N), dtype=cp.uint8)
    span = [(origin[2] + np.arange(size)) % N,
            (origin[1] + np.arange(size)) % N,
            (origin[0] + np.arange(size)) % N]
    covered[np.ix_(span[0], span[1], span[2])] = 1
    origins = {}
    for s in sizes:
        origins[s] = cp.empty((0, 3), dtype=cp.int32)
    origins[size] = cp.asarray(
        [[origin[2] % N, origin[1] % N, origin[0] % N]], dtype=cp.int32)
    return PatchPlan(origins, covered.reshape(-1))


def antisymmetrized(P, first):
    """Antisymmetrized force of the pair, decoded from quanta."""
    second = 1 - first
    a = np.empty(3)
    for axis in range(3):
        component = cp.asnumpy(P.vel[axis]).astype(np.float64)
        a[axis] = component[first] - component[second]
    return 0.5 * P.dv * a


def antisymmetry_quanta(P):
    """Momentum violation of a two-body kick and its deposit size,
    both in quanta."""
    worst = 0.0
    magnitude = 0.0
    for component in P.vel:
        v = cp.asnumpy(component).astype(np.float64)
        worst = max(worst, abs(float(v[0] + v[1])))
        magnitude = max(magnitude, float(np.max(np.abs(v))))
    return worst, magnitude


def cell_positions(cells):
    cid = cp.asnumpy(cells.cid).astype(np.int64)
    local = cp.asnumpy(cells.pos4[:, :3]).astype(np.float64)
    ix = cid % cells.N
    iy = (cid // cells.N) % cells.N
    iz = cid // (cells.N * cells.N)
    cell = np.stack((ix, iy, iz), axis=1)
    return cell + local


# ------------------------------------------- section A: fit holdout

def holdout(cfg, table, coeff):
    dirs = fibonacci_directions(96, 1)
    h = h_over_eps[cfg.softening_law] * cfg.softening_dx
    radii = np.arange(1, 48, dtype=np.float64) / 32.0
    points = (radii[:, None, None] * dirs[None, :, :]).reshape(-1, 3)

    mean = root_mean(table.r_max_dx + 0.125)
    physical = softened_force(points, h, cfg.softening_law)
    wanted = physical - mean.force(points)
    fitted = table_force(points, table, coeff)
    scale = np.linalg.norm(physical, axis=1)
    relative = np.linalg.norm(fitted - wanted, axis=1) / scale
    relative = relative.reshape(len(radii), len(dirs))

    worst_rms = 0.0
    worst_max = 0.0
    worst_r = 0.0
    for i in range(len(radii)):
        rms = math.sqrt(float(np.mean(relative[i] ** 2)))
        maximum = float(np.max(relative[i]))
        if rms > worst_rms:
            worst_rms = rms
            worst_r = radii[i]
        worst_max = max(worst_max, maximum)

    scalar = np.empty((8, 3), dtype=np.float64)
    for i in range(8):
        scalar[i] = softened_force(points[i], h, cfg.softening_law)
    batch_error = float(np.max(np.abs(scalar - physical[:8])))

    print(f"holdout worst RMS     {worst_rms:.6e} at r={worst_r:.5f}")
    print(f"holdout global max    {worst_max:.6e}")
    print(f"spline batch/scalar   {batch_error:.6e}")
    assert np.all(np.isfinite(relative))
    assert worst_rms < 1.0e-3
    assert batch_error == 0.0


# ----------------------------------------- section B: kernel mirror

def kernel_mirror(cfg, table, coeff):
    directions = np.asarray(
        ((1.0, 0.0, 0.0),
         (1.0, 1.0, 0.0),
         (1.0, 2.0, 3.0),
         (-2.0, 1.0, 2.0)), dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = (0.0625, 0.5, 1.0, 1.46875)
    solver = PairSolver(table)
    worst_relative = 0.0
    worst_newton = 0.0
    worst_antisymmetry = 0.0

    for i in range(len(radii)):
        base = np.asarray((12.25, 12.35, 12.45))
        source = base + radii[i] * directions[i]
        P = Particles(cfg)
        zeros = np.zeros(2, dtype=np.float64)
        P.load(
            np.asarray((base[0], source[0])),
            np.asarray((base[1], source[1])),
            np.asarray((base[2], source[2])),
            zeros, zeros, zeros)
        P.sort_by_cell()
        cells = build_cell_list(P, cfg.N)

        position = cell_positions(cells)
        u = position[1] - position[0]
        u -= np.rint(u / cells.N) * cells.N
        expected0 = table_force(u[None, :], table, coeff)[0]
        expected = np.stack((expected0, -expected0), axis=0)
        # Probe quantum: the velocities accumulate integer quanta, so
        # give the expected force ~2^22 of them and decode by the same
        # scale (resolution 2.4e-7 of the force, far under the gate).
        probe = 2.0 ** 22 / np.linalg.norm(expected0)
        solver.kick(cells, P.vel, probe, 1.0)
        measured = np.stack(
            [cp.asnumpy(component).astype(np.float64)
             for component in P.vel], axis=1) / probe
        error = np.linalg.norm(measured - expected, axis=1)
        relative = float(np.max(error) / np.linalg.norm(expected0))
        # The gate is against the Newtonian pair force 1/r^2.  Near the
        # 1.5 dx cutoff the pair force is S minus the PM mean, two terms
        # of ~0.5 that nearly cancel; the kernel forms S in float32, so its
        # error relative to that residual grows while staying ~1e-7 of S.
        newton = float(np.max(error) * np.dot(u, u))
        # In quanta: stochastic rounding dithers the two endpoints
        # independently, so antisymmetry holds to one quantum, not
        # bitwise.
        antisymmetry = float(
            np.max(np.abs(measured[0] + measured[1]))) * probe
        worst_relative = max(worst_relative, relative)
        worst_newton = max(worst_newton, newton)
        worst_antisymmetry = max(worst_antisymmetry, antisymmetry)
        print(
            f"mirror r={radii[i]:.5f}  relative={relative:.6e}  "
            f"of_newton={newton:.6e}  antisymmetry={antisymmetry:.6e}")

    print(f"mirror worst relative {worst_relative:.6e}")
    print(f"mirror worst of 1/r^2 {worst_newton:.6e}")
    print(f"mirror antisymmetry   {worst_antisymmetry:.6e} quanta")
    assert np.isfinite(worst_newton)
    assert worst_newton < 2.0e-5
    assert worst_antisymmetry < 1.5


# ----------------------------------------- section C: routing sweep

def routing_sweep(softening_law, softening_dx):
    N = 64
    radii_dx = [0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3,
                0.375, 0.4, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 1.6, 2.0,
                2.5, 3.0]
    samples = 64
    seed = 7

    cfg = Config(N=N, box_size=float(N), Np=N, cosmology=False,
                 softening_dx=softening_dx, softening_law=softening_law)
    G_m = cfg.G * cfg.mp
    P = Particles(cfg)
    pm = PMGravity(cfg)
    patch = PatchSolver(cfg)
    band = load_table(cfg)
    delta = softening_delta_table(cfg)
    pairs = PairSolver(band, q8_table(band), delta)
    core = CoreSolver(cfg)
    h = h_over_eps[cfg.softening_law] * cfg.softening_dx
    print(f"core q = {core_q}", flush=True)

    print(f"\n{'r/dx':>6}  {'pm RMS':>9} {'pm max':>9}"
          f"  {'band RMS':>9} {'band max':>9}"
          f"  {'patch RMS':>9} {'patch max':>9}"
          f"  {'core RMS':>9} {'core max':>9}"
          f"  {'corebias':>10}  {'corescat':>9}"
          f"   ({samples} pairs)")

    antisym = {}
    for key in ("band", "q8", "core"):
        antisym[key] = (0.0, 0.0, 0.0, -np.inf)
    cutoff = {"band": 1.5, "q8": 0.375, "core": -1.0}

    def track(key, radius):
        quanta, magnitude = antisymmetry_quanta(P)
        excess = quanta - 2.4e-7 * magnitude / radius
        if radius != cutoff[key] and excess > antisym[key][3]:
            antisym[key] = (quanta, magnitude, radius, excess)
        for component in P.vel:
            component.fill(0.0)

    for radius in radii_dx:
        rng = np.random.default_rng(seed + round(radius * 1000))
        err = {"pm": [], "band": [], "q8": [], "core": []}
        par = []
        for sample in range(samples):
            center = rng.random(3) * cfg.box_size
            u = rng.standard_normal(3)
            d = radius * u / np.linalg.norm(u)
            p1 = np.remainder(center + 0.5 * d, cfg.box_size)
            p2 = np.remainder(center - 0.5 * d, cfg.box_size)
            P.load(np.asarray([p1[0], p2[0]]),
                   np.asarray([p1[1], p2[1]]),
                   np.asarray([p1[2], p2[2]]),
                   np.zeros(2), np.zeros(2), np.zeros(2))
            order = cp.asnumpy(P.sort_by_cell())
            first = 0 if order[0] == 0 else 1
            cells = build_cell_list(P, P.cfg.N)
            plan = forced_plan(center, N)

            a_exact = G_m * sample_periodic_ewald(
                d[None, :], cfg.box_size)[0]
            a_soft = a_exact + G_m * (
                d / radius ** 3
                + softened_force(-d, h, cfg.softening_law))
            P.dv = np.linalg.norm(a_soft) * 2.0 ** -21
            scale = P.kick_scale(1.0)

            pairs.kick(cells, P.vel, scale, 1.0)
            track("band", radius)

            pm.kick(P, 1.0, 1.0)
            a = antisymmetrized(P, first)
            err["pm"].append(np.linalg.norm(a - a_exact)
                             / np.linalg.norm(a_exact))
            pairs.kick(cells, P.vel, scale, 1.0)
            a = antisymmetrized(P, first)
            err["band"].append(np.linalg.norm(a - a_soft)
                               / np.linalg.norm(a_soft))
            for component in P.vel:
                component.fill(0.0)

            pairs.kick(
                cells, P.vel, scale, 1.0,
                covered=plan.covered, level=1)
            track("q8", radius)

            pm.kick(P, 1.0, 1.0)
            patch.kick(plan, cells, P.vel, scale, 1.0)
            pairs.kick(
                cells, P.vel, scale, 1.0,
                covered=plan.covered, level=1)
            a = antisymmetrized(P, first)
            err["q8"].append(np.linalg.norm(a - a_soft)
                             / np.linalg.norm(a_soft))
            for component in P.vel:
                component.fill(0.0)

            selected = cp.unique(cells.cid).astype(cp.int32)
            mask = plan.covered.copy()
            mask[selected] = 2
            subcells = build_subcell_list(
                cells, selected, delta.r_max_dx)

            pairs.kick(
                cells, P.vel, scale, 1.0,
                covered=mask, subcells=subcells, level=1)
            track("core", radius)

            pm.kick(P, 1.0, 1.0)
            patch.kick(plan, cells, P.vel, scale, 1.0)
            core.kick(cells, selected, P.vel, scale, 1.0)
            pairs.kick(
                cells, P.vel, scale, 1.0,
                covered=mask, subcells=subcells, level=1)
            a = antisymmetrized(P, first)
            e = (a - a_soft) / np.linalg.norm(a_soft)
            err["core"].append(float(np.linalg.norm(e)))
            par.append(float(np.dot(e, d / radius)))
            for component in P.vel:
                component.fill(0.0)

        rms = {}
        maximum = {}
        for key in ("pm", "band", "q8", "core"):
            rms[key] = math.sqrt(float(np.mean(np.square(err[key]))))
            maximum[key] = float(np.max(err[key]))
        par = np.asarray(par)
        print(f"{radius:6.3f}  {rms['pm']:9.3e} {maximum['pm']:9.3e}"
              f"  {rms['band']:9.3e} {maximum['band']:9.3e}"
              f"  {rms['q8']:9.3e} {maximum['q8']:9.3e}"
              f"  {rms['core']:9.3e} {maximum['core']:9.3e}"
              f"  {np.mean(par):+10.3e}"
              f"  {np.std(par):9.3e}", flush=True)

    print("\npairs antisymmetry (worst violation per path):")
    for key in antisym:
        quanta, magnitude, radius, excess = antisym[key]
        print(f"  {key:4s}  {quanta:8.1f} quanta of {magnitude:.3e}"
              f" deposited at r/dx={radius:.3f}  excess={excess:+.2f}")
        assert excess < 2.5
    pm.free()
    patch.free()


# --------------------------------------- section D: patch telescope

def telescope():
    L = 16.0
    samples = 64
    seed = 17
    radii = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4,
             1.5, 1.6, 1.8, 2.0)

    parent_cfg = Config(
        N=16, box_size=L, Np=16, cosmology=False,
        patch_batch=4)
    child_cfg = Config(
        N=64, box_size=L, Np=16, cosmology=False)
    root_cfg = Config(
        N=64, box_size=4.0 * L, Np=64,
        cosmology=False)

    def pair(cfg, p1, p2):
        P = Particles(cfg)
        P.load(np.asarray((p1[0], p2[0])),
               np.asarray((p1[1], p2[1])),
               np.asarray((p1[2], p2[2])),
               np.zeros(2), np.zeros(2), np.zeros(2))
        P.dv = cfg.G * cfg.mp / (cfg.dx * cfg.dx) * 2.0 ** -24
        order = cp.asnumpy(P.sort_by_cell())
        first = 0 if order[0] == 0 else 1
        return P, first

    parent_pm = PMGravity(parent_cfg)
    child_pm = PMGravity(child_cfg)
    root_pm = PMGravity(root_cfg)
    patch = PatchSolver(parent_cfg)
    print("\n r/dx   root physical       child physical"
          "          scaled copy          telescope")
    print("         RMS       max       RMS       max"
          "       RMS       max       RMS       max")

    worst = {"copy": 0.0, "telescope": 0.0}
    for radius in radii:
        errors = {"root": [], "child": [], "copy": [], "telescope": []}
        rng = np.random.default_rng(seed + round(1000 * radius))
        for sample in range(samples):
            center = 3.0 + 6.0 * rng.random(3)
            n = rng.standard_normal(3)
            n /= np.linalg.norm(n)
            d = radius * n
            p1 = center + 0.5 * d
            p2 = center - 0.5 * d

            Pparent, first_parent = pair(parent_cfg, p1, p2)
            cells = build_cell_list(Pparent, parent_cfg.N)
            parent_pm.kick(Pparent, 1.0, 1.0)
            patch.kick(
                forced_plan(center, parent_cfg.N), cells, Pparent.vel,
                Pparent.kick_scale(1.0), 1.0)
            aparent_patch = antisymmetrized(Pparent, first_parent)

            Pchild, first_child = pair(child_cfg, p1, p2)
            child_pm.kick(Pchild, 1.0, 1.0)
            achild = antisymmetrized(Pchild, first_child)

            Proot, first_root = pair(root_cfg, 4.0 * p1, 4.0 * p2)
            root_pm.kick(Proot, 1.0, 1.0)
            aroot = antisymmetrized(Proot, first_root)

            exact_child = (child_cfg.G * child_cfg.mp
                           * sample_periodic_ewald(d[None, :], L)[0])
            exact_root = (root_cfg.G * root_cfg.mp
                          * sample_periodic_ewald(
                              (4.0 * d)[None, :], 4.0 * L)[0])
            child_scale = np.linalg.norm(achild)
            errors["root"].append(float(
                np.linalg.norm(aroot - exact_root)
                / np.linalg.norm(exact_root)))
            errors["child"].append(float(
                np.linalg.norm(achild - exact_child)
                / np.linalg.norm(exact_child)))
            errors["copy"].append(float(
                np.linalg.norm(achild - 16.0 * aroot) / child_scale))
            errors["telescope"].append(float(
                np.linalg.norm(aparent_patch - achild) / child_scale))

        values = []
        for key in ("root", "child", "copy", "telescope"):
            a = np.asarray(errors[key])
            values.append(math.sqrt(float(np.mean(a * a))))
            values.append(float(np.max(a)))
        worst["copy"] = max(worst["copy"], values[4])
        worst["telescope"] = max(worst["telescope"], values[6])
        print(f"{radius:5.2f}  "
              f"{values[0]:8.2e} {values[1]:8.2e}  "
              f"{values[2]:8.2e} {values[3]:8.2e}  "
              f"{values[4]:8.2e} {values[5]:8.2e}  "
              f"{values[6]:8.2e} {values[7]:8.2e}", flush=True)

    print(f"\ntelescope worst RMS   copy {worst['copy']:.2e}"
          f"  telescope {worst['telescope']:.2e}")
    assert worst["copy"] < 1.0e-5
    assert worst["telescope"] < 2.0e-5
    parent_pm.free()
    child_pm.free()
    root_pm.free()
    patch.free()


# ---------------------------------- section E: phase mean response

def root_pair_force(solver, rho, source, target, cfg):
    # Probe quantum: 2^24 velocity quanta per unit table force, which
    # at pf = 1/G is mp / dx^2; the gather divides its impulse by dv.
    target.dv = cfg.mp / (cfg.dx * cfg.dx) * 2.0 ** -24
    spectra = []
    for phase in range(2):
        rho[phase].fill(0)
        deposit_tsc(source, rho[phase], phase)
        spectra.append(solver.density_hat(rho[phase]))
    phi0, phi1 = solver.potential(spectra[0], spectra[1], pf=1.0 / cfg.G)
    gather_kick_bcc18(target, phi0, phi1, 1.0)
    return target.dv * np.stack(
        [cp.asnumpy(component).astype(np.float64)
         for component in target.vel], axis=1)


def phase_mean(table, coeff, softening_law, softening_dx):
    cfg = Config(
        N=64, box_size=64.0, Np=64, cosmology=False,
        softening_dx=softening_dx, softening_law=softening_law)
    radii = np.arange(1, 48, dtype=np.float64) / 32.0
    dirs = fibonacci_sphere(192)
    h = h_over_eps[cfg.softening_law] * cfg.softening_dx
    points = (radii[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    pp = table_force(points, table, coeff)
    physical = softened_force(points, h, cfg.softening_law)
    scale = np.linalg.norm(physical, axis=1).reshape(len(radii), len(dirs))

    solver = PotentialSolver(cfg)
    rho = [allocate_grid(cfg), allocate_grid(cfg)]
    sumsq = np.zeros(len(radii), dtype=np.float64)
    maximum = np.zeros(len(radii), dtype=np.float64)
    mean_error = np.zeros((len(radii), len(dirs), 3), dtype=np.float64)
    phase_n = 6
    nphase = phase_n ** 3
    zeros1 = np.zeros(1, dtype=np.float64)
    zeros = np.zeros(len(points), dtype=np.float64)

    for iz in range(phase_n):
        for iy in range(phase_n):
            for ix in range(phase_n):
                phase = (np.asarray((ix, iy, iz), dtype=np.float64) + 0.5)
                phase /= phase_n
                source_position = np.asarray((32.0, 32.0, 32.0)) + phase
                target_position = source_position[None, :] - points

                source = Particles(cfg)
                source.load(
                    source_position[0:1], source_position[1:2],
                    source_position[2:3], zeros1, zeros1, zeros1)
                target = Particles(cfg)
                target.load(
                    target_position[:, 0], target_position[:, 1],
                    target_position[:, 2], zeros, zeros, zeros)
                pm = root_pair_force(solver, rho, source, target, cfg)

                error = (pm + pp - physical).reshape(
                    len(radii), len(dirs), 3)
                relative = np.linalg.norm(error, axis=2) / scale
                sumsq += np.sum(relative * relative, axis=1)
                maximum = np.maximum(maximum, np.max(relative, axis=1))
                mean_error += error

    mean_error /= nphase
    mean_relative = np.linalg.norm(mean_error, axis=2) / scale
    rms = np.sqrt(sumsq / (nphase * len(dirs)))
    mean_rms = np.sqrt(np.mean(mean_relative * mean_relative, axis=1))
    worst = int(np.argmax(rms))
    largest = int(np.argmax(maximum))
    print(f"TOTAL worst RMS       {rms[worst]:.6e} at r={radii[worst]:.5f}")
    print(
        f"TOTAL global max      {maximum[largest]:.6e} "
        f"at r={radii[largest]:.5f}")
    print(f"TOTAL mean worst RMS  {float(np.max(mean_rms)):.6e}")
    assert np.all(np.isfinite(rms))
    assert np.all(np.isfinite(maximum))
    assert float(np.max(mean_rms)) < 1.0e-3
    assert rms[worst] < 1.0e-2
    solver.free()


def main():
    start = time.perf_counter()
    softening_law = "gadget_spline"
    softening_dx = 0.05
    if len(sys.argv) > 1:
        softening_law = sys.argv[1]
    if len(sys.argv) > 2:
        softening_dx = float(sys.argv[2])
    cfg = Config(N=32, box_size=32.0, cosmology=False,
                 softening_dx=softening_dx, softening_law=softening_law)
    table = load_table(cfg)
    coeff = cp.asnumpy(table.coeff).astype(np.float64)
    assert coeff.shape == (table.nr,)
    assert np.all(np.isfinite(coeff))

    print("===== A table-fit holdout =====", flush=True)
    holdout(cfg, table, coeff)
    print("\n===== B kernel mirror =====", flush=True)
    kernel_mirror(cfg, table, coeff)
    print("\n===== C routing sweep =====", flush=True)
    routing_sweep(softening_law, softening_dx)
    print("\n===== D patch telescope =====", flush=True)
    telescope()
    print("\n===== E phase mean response =====", flush=True)
    phase_mean(table, coeff, softening_law, softening_dx)
    print(f"\nALL SECTIONS GREEN  ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
