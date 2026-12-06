"""cuap3mpy -- GPU cosmological N-body simulation (CuPy).

    import cuap3mpy as cap
    sim = cap.Simulation(N=512, box=350.0, Om0=0.3, sigma8=0.8)
    sim.run("snap.hdf5")
    sim.P.pos, sim.P.vel, sim.halos

Every CuPy allocation goes through the driver's stream-ordered pool
(``cudaMallocAsync``), set here once before any array exists: physical
pages map into fresh address ranges without block-splitting fragmentation
(L100N512 peaks at 16.0 GiB live and completes on a 24 GB card).

``Simulation`` (simulation.py) is the one-call entry point; the solver
itself is ``core`` (state), ``gravity`` + ``forces`` (the force split),
``resident`` / ``streaming`` (the two drivers), ``ic`` and ``halos``.
"""

import cupy as cp

pool = cp.cuda.MemoryAsyncPool()
cp.cuda.set_allocator(pool.malloc)

__version__ = "0.1.0"

from .core import Config
from .power import power_spectrum
from .simulation import Simulation, find_halos
from .snapshot import (
    Halos,
    load_halos,
    load_ids,
    load_snapshot,
    save_gadget,
    save_halos,
    save_output,
    save_snapshot,
)
