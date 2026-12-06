"""Simulation state and cosmological inputs.

Reading order:
    config.py           the one dataclass every module reads
    particles.py        SoA store: uint32 fixed-point positions +
                        int32 fixed-point velocities, with the CUDA
                        pack / drift kernels; impulse-based, no
                        acceleration array
    cosmology.py        FLRW background E(a) (matter, radiation,
                        Lambda), leapfrog clocks, growth (one RK4 for
                        table and LPT)
    linear_power.py     z=0 P(k), sigma8-normalized: Eisenstein--Hu fit
                        or the cached CAMB/CLASS transfer table
    time_schedule.py    formation-shaped power-law nodes and the dt
                        tables the driver steps with
"""

from .config import Config
from .particles import Particles
from .cosmology import Cosmology
from .linear_power import LinearPower
