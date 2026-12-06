"""Unified command-line entry point in physical units (Mpc/h, km/s, Msun/h).

    python -m cuap3mpy --N 512 --box 350 --out snap.hdf5 --halos halos.hdf5
    python -m cuap3mpy --music IC.hdf5 --zout 2,1 --ids --out snap.hdf5
"""

import argparse
import builtins
import time

from . import pool
from .simulation import Simulation

t0 = time.perf_counter()
orig_print = builtins.print


def stamped(msg="", flush=False):
    orig_print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=flush)


def parse_args():
    p = argparse.ArgumentParser(
        prog="cuap3mpy",
        description="GPU cosmological N-body simulation (adaptive P3M on CuPy).",
    )
    p.add_argument("--N", type=int, default=512,
                   help="Particle lattice and root PM grid size N (N^3 particles).")
    p.add_argument("--box", type=float, default=350.0,
                   help="Comoving box size in Mpc/h (default: 350).")
    p.add_argument("--music", type=str, default=None,
                   help="Path to a MUSIC / Gadget HDF5 initial-condition file.")
    p.add_argument("--out", type=str, default=None,
                   help="Output snapshot path (.hdf5/.h5 -> Gadget HDF5, else directory).")
    p.add_argument("--halos", type=str, default=None,
                   help="Output z=0 FoF halo catalog path (.hdf5/.h5 or .npz).")
    p.add_argument("--no-halos", action="store_true",
                   help="Skip z=0 FoF halo finding when --halos is not given.")
    p.add_argument("--ids", action="store_true",
                   help="Carry persistent particle IDs across steps and snapshots.")
    p.add_argument("--zout", type=str, default="",
                   help="Comma-separated intermediate snapshot redshifts (e.g. 3,2,1,0.5).")
    p.add_argument("--Om0", type=float, default=0.3)
    p.add_argument("--OmL", type=float, default=0.7)
    p.add_argument("--Ob0", type=float, default=0.048)
    p.add_argument("--h", type=float, default=0.7)
    p.add_argument("--sigma8", type=float, default=0.8)
    p.add_argument("--ns", type=float, default=0.96)
    p.add_argument("--z-init", type=float, default=99.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--transfer", choices=("eh98", "camb", "class"), default="eh98")
    p.add_argument("--Tcmb", type=float, default=2.725)
    p.add_argument("--Neff", type=float, default=3.044)
    p.add_argument("--w0", type=float, default=-1.0)
    p.add_argument("--wa", type=float, default=0.0)
    p.add_argument("--ic", choices=("gaussian", "fixed", "inverted", "fixed_inverted"),
                   default="gaussian")
    p.add_argument("--softening", type=float, default=0.05,
                   help="Nominal softening eps in root cells dx (default: 0.05).")
    p.add_argument("--softening-law", choices=("gadget_spline", "single_spline"),
                   default="gadget_spline")
    p.add_argument("--streaming", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--steps", type=int, default=None,
                   help="Optional step cap for short test runs.")
    return p.parse_args()


def main():
    args = parse_args()
    builtins.print = stamped

    zout = ()
    if args.zout:
        zout = tuple([float(z) for z in args.zout.split(",")])
    streaming = "auto"
    if args.streaming == "true":
        streaming = True
    elif args.streaming == "false":
        streaming = False

    sim = Simulation(
        N=args.N, box=args.box,
        Om0=args.Om0, OmL=args.OmL, Ob0=args.Ob0, h=args.h,
        sigma8=args.sigma8, ns=args.ns, z_init=args.z_init, seed=args.seed,
        transfer=args.transfer, Tcmb=args.Tcmb, Neff=args.Neff,
        w0=args.w0, wa=args.wa, ic=args.ic, zout=zout, ids=args.ids,
        softening=args.softening, softening_law=args.softening_law,
        streaming=streaming, music=args.music,
    )
    if args.steps is not None:
        sim.driver.schedule.nsteps = min(args.steps, sim.driver.schedule.nsteps)
    nsteps = sim.driver.schedule.nsteps

    want_halos = (args.halos is not None) or (not args.no_halos)
    t1 = time.perf_counter()
    sim.run(args.out, halos=want_halos)
    dt = time.perf_counter() - t1

    if args.halos is not None:
        sim.save_halos(args.halos)
        print(f"halos saved: {args.halos} ({sim.halos.n} groups)", flush=True)
    elif sim.halos is not None:
        print(f"FoF halos: {sim.halos.n} groups", flush=True)
    print(f"DONE: {nsteps} steps, run+post {dt:.1f} s, "
          f"pool peak {pool.total_bytes() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
