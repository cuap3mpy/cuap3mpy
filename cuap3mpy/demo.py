"""End-to-end demo: 2LPT initial conditions at z = 99 evolved to z = 0.

    python -m cuap3mpy.demo [snap.hdf5 | snap_dir]

128^3 particles in a 100 Mpc/h box (Om0 = 0.3, sigma8 = 0.8, seed 42),
built and evolved on the GPU with no input data.  Prints the run time,
the z = 0 matter power spectrum beside linear theory, and the FoF halo
counts.  On the largest scales P / P_lin stays near 1 (scattered by the
few modes per shell); it rises where structure has collapsed.  With an
argument the z = 0 particles are saved (.hdf5/.h5 -> Gadget HDF5, else
the fixed-point snapshot directory).
"""

import sys
import time

import cupy as cp
import numpy as np

from .core import LinearPower
from .simulation import Simulation

shells = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)   # printed k / k_f


def main():
    start = time.perf_counter()
    out = sys.argv[1] if len(sys.argv) > 1 else None
    sim = Simulation(N=128, box=100.0, seed=42)
    sim.run(out)
    run_time = time.perf_counter() - start

    k, P, nmodes = sim.power_spectrum(256)
    Plin = cp.asnumpy(LinearPower(sim.cfg)(cp.asarray(k)))
    print(f"\nz = {1.0 / sim.a - 1.0:.3f}: matter power spectrum")
    print(f"{'k [h/Mpc]':>10} {'P [(Mpc/h)^3]':>14} {'P_lin':>11} "
          f"{'P/P_lin':>8} {'modes':>7}")
    for i in range(len(shells)):
        j = shells[i] - 1
        print(f"{k[j]:10.4f} {P[j]:14.4e} {Plin[j]:11.4e} "
              f"{P[j] / Plin[j]:8.3f} {nmodes[j]:7.0f}")

    h = sim.halos
    m = h.m200c[h.valid]
    print(f"\nFoF halos (b = 0.2, >= 20 particles): {h.n}, "
          f"reaching 200 rho_crit: {m.size}")
    print(f"  M200c > 1e12 / 1e13 / 1e14 Msun/h: "
          f"{np.count_nonzero(m > 1e12)} / {np.count_nonzero(m > 1e13)} / "
          f"{np.count_nonzero(m > 1e14)}")
    top = np.sort(m)[::-1][:5]
    print("  five largest M200c [Msun/h]: "
          + "  ".join([f"{top[i]:.3e}" for i in range(top.size)]))

    print(f"\nsimulation {run_time:.0f} s, total "
          f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
