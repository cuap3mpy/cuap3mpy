"""Run a production simulation from a MUSIC HDF5 IC to a = 1.

    python -m cuap3mpy.run_music <ic.hdf5> <out> \
        [resident|streaming] [eps_dx] [law]

Direct GPU by default; ``streaming`` hands the loaded particles to the
host-resident ``StreamingSimulation`` instead.  ``eps_dx`` is the softening
in root cells (default 0.05), ``law`` the softening law (default
gadget_spline, AREPO's; single_spline matches Abacus).  ``out`` ending in
``.hdf5``/``.h5`` writes a Gadget HDF5 file, else the fixed-point directory.
"""

import builtins
import sys
import time

import cupy as cp

from .ic.gadget import build_simulation_from_gadget_ic
from .resident import ResidentSimulation
from .snapshot import save_output
from .streaming.sim import StreamingSimulation

t0 = time.perf_counter()
orig_print = builtins.print


def stamped(msg="", flush=False):
    orig_print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=flush)


def main():
    builtins.print = stamped
    ic_path = sys.argv[1]
    snap_out = sys.argv[2]

    streaming = len(sys.argv) > 3 and sys.argv[3] == "streaming"
    eps = 0.05
    if len(sys.argv) > 4:
        eps = float(sys.argv[4])
    law = "gadget_spline"
    if len(sys.argv) > 5:
        law = sys.argv[5]

    sim = build_simulation_from_gadget_ic(ResidentSimulation, ic_path,
                                          verbose=True, softening_dx=eps,
                                          softening_law=law)
    if streaming:
        resident = sim
        sim = StreamingSimulation(resident.cfg)
        sim.load(resident.P)
        del resident
    cp.fft.config.get_plan_cache().clear()
    nsteps = sim.schedule.nsteps
    print(f"setup done, {nsteps} steps begin"
          + (" (streaming)" if streaming else ""))

    t1 = time.perf_counter()
    sim.run(snap_out)
    cp.cuda.Device().synchronize()
    dt = time.perf_counter() - t1
    print(f"RUN DONE: {nsteps} steps in {dt:.1f} s"
          f" = {dt / nsteps:.3f} s/step avg,"
          f" final a={sim.cosmo.a:.6f} z={sim.cosmo.z:.3f}")

    if streaming:
        qpos = sim.host.pos
        qvel = sim.host.vel
        pid = sim.host.pid
        dv = sim.dv
    else:
        qpos = tuple(cp.asnumpy(q) for q in sim.P.pos)
        qvel = tuple(cp.asnumpy(q) for q in sim.P.vel)
        pid = None if sim.P.pid is None else cp.asnumpy(sim.P.pid)
        dv = sim.P.dv
    save_output(snap_out, qpos, qvel, sim.cfg, sim.cosmo.a, dv, pid=pid)
    print(f"snapshot saved: {snap_out}")


if __name__ == "__main__":
    main()
