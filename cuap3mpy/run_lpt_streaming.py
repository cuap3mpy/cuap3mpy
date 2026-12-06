"""Streaming run from an internal lattice 2LPT IC, written straight
into the host store (no device copy of the particles -- the N = 1008
path).

    python -m cuap3mpy.run_lpt_streaming <N> <box_code> <steps|all> <out> \
        [softening_law] [core_fft_threshold] [eps_dx] [patch_trigger_rho] \
        [transfer] [ic] [w0] [wa] [zout]

``transfer`` is ``eh98`` (default), ``camb`` or ``class``; it sets the
linear power, and camb/class add radiation to the background E(a).
``ic`` is ``gaussian`` (default), ``fixed``, ``inverted`` or
``fixed_inverted``; a paired-fixed pair is ``fixed`` and
``fixed_inverted`` (same seed).  ``w0`` and ``wa`` set the CPL dark
energy w(a) = w0 + wa (1 - a) (default -1, 0: Lambda).  ``zout`` lists
snapshot redshifts before the end, comma separated (``3,2,1,0.5``); each
is saved beside ``out`` (.hdf5/.h5 -> Gadget HDF5, else fixed-point
directory).
"""

import builtins
import sys
import time

import cupy as cp

from . import pool
from .core import Config, Cosmology, LinearPower, Particles
from .ic import init_lattice_lpt
from .snapshot import save_output
from .streaming.sim import StreamingSimulation

t0 = time.perf_counter()
orig_print = builtins.print


def stamped(msg="", flush=False):
    orig_print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=flush)


def main():
    builtins.print = stamped
    N = int(sys.argv[1])
    box = float(sys.argv[2])
    steps = sys.argv[3]
    out = sys.argv[4]
    softening_law = "gadget_spline"
    if len(sys.argv) > 5:
        softening_law = sys.argv[5]

    cfg = Config(N=N, Np=N, box_size=box, cosmology=True, output_every=10,
                 softening_law=softening_law)
    if len(sys.argv) > 6:
        cfg.core_fft_threshold = float(sys.argv[6])
    if len(sys.argv) > 7:
        cfg.softening_dx = float(sys.argv[7])
    if len(sys.argv) > 8:
        cfg.patch_trigger_rho = float(sys.argv[8])
    if len(sys.argv) > 9:
        cfg.transfer = sys.argv[9]
    ic = "gaussian"
    if len(sys.argv) > 10:
        ic = sys.argv[10]
    if len(sys.argv) > 11:
        cfg.w0 = float(sys.argv[11])
    if len(sys.argv) > 12:
        cfg.wa = float(sys.argv[12])
    if len(sys.argv) > 13:
        cfg.zout = tuple([float(z) for z in sys.argv[13].split(",")])
    # IC before the driver: the root and tile grids are resident from
    # construction on, and the IC's spectra need the card to themselves.
    P = Particles(cfg)
    host = init_lattice_lpt(P, Cosmology(cfg), LinearPower(cfg), seed=42,
                            host=True, fixed="fixed" in ic,
                            inverted="inverted" in ic)
    print(f"IC done, pool {pool.total_bytes() / 2**30:.2f} GiB")
    sim = StreamingSimulation(cfg)
    sim.load(P, host)
    print(f"decomposed: bounds {sim.bounds.tolist()}, "
          f"ghosts {[int(g[0].size) for g in sim.ghosts]}")
    if steps != "all":
        sim.schedule.nsteps = min(int(steps), sim.schedule.nsteps)
    nsteps = sim.schedule.nsteps
    print(f"setup done, {nsteps} steps begin")

    t1 = time.perf_counter()
    snapshots = None
    if out != "-":
        snapshots = out
    sim.run(snapshots)
    cp.cuda.Device().synchronize()
    dt = time.perf_counter() - t1
    print(f"RUN DONE: {nsteps} steps in {dt:.1f} s"
          f" = {dt / nsteps:.3f} s/step avg,"
          f" final a={sim.cosmo.a:.6f} z={sim.cosmo.z:.3f},"
          f" pool peak {pool.total_bytes() / 2**30:.2f} GiB")

    if out == "-":
        return
    save_output(
        out, sim.host.pos, sim.host.vel, cfg, sim.cosmo.a, sim.dv,
        pid=sim.host.pid
    )
    print(f"snapshot saved: {out}")


if __name__ == "__main__":
    main()
