"""Load Gadget-style HDF5 initial conditions, including MUSIC outputs."""

import cupy as cp
import h5py
import numpy as np

from ..core import Config


def build_simulation_from_gadget_ic(
    simulation_class,
    filename,
    *,
    verbose=False,
    **config_overrides,
):
    """Construct a simulation directly from a Gadget-style HDF5 IC."""
    with h5py.File(filename, "r") as handle:
        header = dict(handle["Header"].attrs)
        coordinates = handle["PartType1/Coordinates"][:]
        velocities = handle["PartType1/Velocities"][:]
        pids = None
        if config_overrides.get("ids", False) and "ParticleIDs" in handle["PartType1"]:
            pids = handle["PartType1/ParticleIDs"][:]

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("PartType1/Coordinates must have shape (n, 3)")
    if velocities.shape != coordinates.shape:
        raise ValueError(
            "PartType1/Velocities must match Coordinates shape")

    particle_count = int(coordinates.shape[0])
    nside = round(particle_count ** (1.0 / 3.0))
    if nside ** 3 != particle_count:
        raise ValueError(
            f"IC particle count {particle_count} is not a perfect cube")

    h = float(header["HubbleParam"])
    a_init = float(header["Time"])
    box_code = float(header["BoxSize"]) / h
    cfg = Config(
        N=nside,
        box_size=box_code,
        Np=nside,
        cosmology=True,
        Om0=float(header["Omega0"]),
        OmL=float(header["OmegaLambda"]),
        h=h,
        a_init=a_init,
        **config_overrides,
    )

    if verbose:
        print(
            "IC: box %.1f kpc (%.1f Mpc/h)  "
            "a_init %.4f (z=%.1f)  N=%d^3"
            % (
                box_code,
                float(header["BoxSize"]) * 1e-3,
                a_init,
                1.0 / a_init - 1.0,
                nside,
            ),
            flush=True,
        )
        mass_cfg = (
            cfg.Om0 * cfg.rho_crit * box_code ** 3
            / particle_count * h
        )
        mass_file = float(header["MassTable"][1])
        print(
            "mass check: file MassTable[1]=%.6f  "
            "cfg-implied=%.6f  ratio=%.5f"
            % (mass_file, mass_cfg, mass_file / mass_cfg),
            flush=True,
        )
        u_rms = float(
            np.sqrt(np.mean(velocities.astype(np.float64) ** 2))
            * np.sqrt(3)
        )
        print(
            "|u| rms = %.1f km/s "
            "(3D; linear-theory scale ~400 at z=99)" % u_rms,
            flush=True,
        )

    if pids is not None and pids.shape != (particle_count,):
        raise ValueError("PartType1/ParticleIDs must have shape (n,)")
    if pids is not None and pids.dtype != np.uint32:
        if particle_count < 2**32 and int(pids.max()) < 2**32:
            pids = pids.astype(np.uint32)
        else:
            pids = pids.astype(np.uint64)

    sim = simulation_class(cfg)
    px = cp.asarray(coordinates[:, 0], dtype=cp.float64) / h % box_code
    py = cp.asarray(coordinates[:, 1], dtype=cp.float64) / h % box_code
    pz = cp.asarray(coordinates[:, 2], dtype=cp.float64) / h % box_code
    del coordinates
    velocity_factor = a_init ** 1.5
    vx = cp.asarray(velocities[:, 0], dtype=cp.float64) * velocity_factor
    vy = cp.asarray(velocities[:, 1], dtype=cp.float64) * velocity_factor
    vz = cp.asarray(velocities[:, 2], dtype=cp.float64) * velocity_factor
    del velocities
    sim.P.load(px, py, pz, vx, vy, vz, pid=pids)
    del px, py, pz, vx, vy, vz, pids
    return sim
