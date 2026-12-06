"""cuap3mpy snapshot and halo-catalog I/O.

One native particle snapshot is a directory containing ``header.json``,
``qpos.npy``, ``qvel.npy``, and (when ``cfg.ids`` is enabled) ``pid.npy``.
Positions have shape ``(3, n)`` and dtype uint32 with
``x = (q + 0.5) L / 2**32``; velocities have shape ``(3, n)`` and dtype int32
with ``p = q dv``, the code velocity ``a v_pec`` in km/s.  The arrays are
separate so all remain mmap-readable.

``save_gadget`` writes the same state as a minimal single-precision
Gadget/AREPO HDF5 file: ``Header`` plus ``PartType1/Coordinates`` (kpc/h),
``Velocities`` (Gadget's ``u = v_pec / sqrt(a)``, km/s) and ``ParticleIDs``.
When persistent IDs were tracked (``ids=True``), ``ParticleIDs`` stores them
across snapshots; otherwise it stores ``0 .. n - 1`` in file order.

``save_output`` dispatches particle snapshots by suffix: ``.hdf5`` / ``.h5``
writes Gadget HDF5, anything else writes the native fixed-point directory.

``save_halos`` / ``load_halos`` write and read FoF halo catalogs (``Halos``)
as HDF5 (default, ``Header`` + ``Halos/*``) or ``.npz``.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np

chunk = 1 << 24          # particles converted per HDF5 write

format_name = "cuap3mpy snapshot"
legacy_name = "ExactDiscreteSolver snapshot"
format_version = 1
halo_format_name = "cuap3mpy halo catalog"
halo_format_version = 1


@dataclass
class Halos:
    npart: np.ndarray          # (nh,) int32 FoF members (>= 20)
    m200c: np.ndarray          # (nh,) float64 Msun/h
    r200c: np.ndarray          # (nh,) float64 Mpc/h
    vmax: np.ndarray           # (nh,) float64 km/s
    center: np.ndarray         # (3, nh) float64 shrinking-sphere centre, Mpc/h
    aperture_mass: np.ndarray  # (4, nh) float64 mass within 1, 2, 4, 8 eps, Msun/h
    valid: np.ndarray          # (nh,) bool: the group reaches 200 rho_crit

    @property
    def n(self):
        return self.npart.size


def is_gadget(path):
    """True when ``path`` asks for a Gadget HDF5 file (.hdf5 or .h5)."""
    return Path(path).suffix.lower() in (".hdf5", ".h5")


def zout_path(out, z):
    """Intermediate-redshift path beside ``out``: ``snap_z3.hdf5`` or ``snap_z3``."""
    path = Path(out)
    if is_gadget(path):
        return path.with_name(f"{path.stem}_z{z:g}{path.suffix}")
    return Path(f"{out}_z{z:g}")


def save_output(path, qpos, qvel, cfg, a, dv, pid=None):
    """Write Gadget HDF5 for .hdf5/.h5 paths, else a fixed-point directory."""
    if is_gadget(path):
        save_gadget(path, qpos, qvel, cfg, a, dv, pid=pid)
    else:
        save_snapshot(path, qpos, qvel, cfg, a, dv, pid=pid)


def write_npy(path, q):
    """Write three component arrays as one (3, n) .npy file, one axis at a time.

    Plain sequential writes, not a memmap: a mapped output keeps every written
    page in the process RSS (+24.6 GB at N = 1008) until it is unmapped.
    """
    with path.open("xb") as file:
        np.lib.format.write_array_header_1_0(file, {
            "descr": np.lib.format.dtype_to_descr(q[0].dtype),
            "fortran_order": False,
            "shape": (3, q[0].size),
        })
        for axis in range(3):
            q[axis].tofile(file)


def write_1d_npy(path, arr):
    """Write one 1D array sequentially as a .npy file without mmap RSS."""
    with path.open("xb") as file:
        np.lib.format.write_array_header_1_0(file, {
            "descr": np.lib.format.dtype_to_descr(arr.dtype),
            "fortran_order": False,
            "shape": (arr.size,),
        })
        arr.tofile(file)


def save_snapshot(path, qpos, qvel, cfg, a, dv, pid=None):
    """Atomically publish one fixed-point particle snapshot directory."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"snapshot already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_name(path.name + ".building")
    building.mkdir()

    npart = qpos[0].size
    write_npy(building / "qpos.npy", qpos)
    write_npy(building / "qvel.npy", qvel)
    if pid is not None:
        write_1d_npy(building / "pid.npy", pid)

    header = {
        "format": format_name,
        "version": format_version,
        "npart": npart,
        "has_ids": pid is not None,
        "N": cfg.N,
        "Np": cfg.Np,
        "box_size": cfg.box_size,
        "box_hmpc": cfg.box_hmpc,
        "a": a,
        "dv": dv,
        "cosmology": cfg.cosmology,
        "Om0": cfg.Om0,
        "OmL": cfg.OmL,
        "Ob0": cfg.Ob0,
        "h": cfg.h,
        "sigma8": cfg.sigma8,
        "ns": cfg.ns,
        "a_init": cfg.a_init,
        "transfer": cfg.transfer,
        "Tcmb": cfg.Tcmb,
        "Neff": cfg.Neff,
        "w0": cfg.w0,
        "wa": cfg.wa,
        "softening_dx": cfg.softening_dx,
        "softening_law": cfg.softening_law,
        "patch_trigger_rho": cfg.patch_trigger_rho,
        "core_fft_threshold": cfg.core_fft_threshold,
        "patch_batch": cfg.patch_batch,
        "vmax": cfg.vmax,
        "unit_length_in_cm": cfg.unit_length_in_cm,
        "unit_mass_in_g": cfg.unit_mass_in_g,
        "unit_velocity_in_cm_per_s": cfg.unit_velocity_in_cm_per_s,
    }
    with (building / "header.json").open("x") as file:
        json.dump(header, file, indent=2)
        file.write("\n")
    building.rename(path)


def save_gadget(path, qpos, qvel, cfg, a, dv, pid=None):
    """Atomically write one single-precision Gadget HDF5 snapshot."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"snapshot already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_name(path.name + ".building")

    npart = qpos[0].size
    box = cfg.box_hmpc * 1000.0                         # kpc/h
    idtype = np.uint32
    if npart >= 2**32:
        idtype = np.uint64
    if pid is not None:
        idtype = pid.dtype
    with h5py.File(building, "x") as file:
        head = file.create_group("Header")
        counts = np.array([0, npart % 2**32, 0, 0, 0, 0], dtype=np.uint32)
        high = np.array([0, npart >> 32, 0, 0, 0, 0], dtype=np.uint32)
        head.attrs["NumPart_ThisFile"] = counts
        head.attrs["NumPart_Total"] = counts
        head.attrs["NumPart_Total_HighWord"] = high
        # Particle mass in 10^10 Msun/h (the code mass unit is 10^10 Msun).
        head.attrs["MassTable"] = np.array(
            [0.0, cfg.mp * cfg.h, 0.0, 0.0, 0.0, 0.0])
        head.attrs["Time"] = a
        head.attrs["Redshift"] = 1.0 / a - 1.0
        head.attrs["BoxSize"] = box
        head.attrs["NumFilesPerSnapshot"] = 1
        head.attrs["Omega0"] = cfg.Om0
        head.attrs["OmegaLambda"] = cfg.OmL
        head.attrs["OmegaBaryon"] = cfg.Ob0
        head.attrs["HubbleParam"] = cfg.h
        head.attrs["Flag_DoublePrecision"] = 0
        head.attrs["PersistentParticleIDs"] = int(pid is not None)

        part = file.create_group("PartType1")
        x = part.create_dataset("Coordinates", (npart, 3), dtype=np.float32)
        u = part.create_dataset("Velocities", (npart, 3), dtype=np.float32)
        ids = part.create_dataset("ParticleIDs", (npart,), dtype=idtype)
        for p0 in range(0, npart, chunk):
            p1 = min(p0 + chunk, npart)
            xc = np.empty((p1 - p0, 3), dtype=np.float32)
            uc = np.empty((p1 - p0, 3), dtype=np.float32)
            for c in range(3):
                xc[:, c] = (qpos[c][p0:p1] + 0.5) * (box / 2.0**32)
                # p = q dv = a v_pec, and Gadget stores v_pec / sqrt(a).
                uc[:, c] = qvel[c][p0:p1] * (dv / a**1.5)
            # float32 rounds the last quanta below box up to box itself.
            xc[xc >= np.float32(box)] = 0.0
            x[p0:p1] = xc
            u[p0:p1] = uc
            if pid is not None:
                ids[p0:p1] = pid[p0:p1]
            else:
                ids[p0:p1] = np.arange(p0, p1, dtype=idtype)
    building.rename(path)


def load_snapshot(path):
    """Return mmap-backed qpos/qvel arrays and the snapshot header."""
    path = Path(path)
    with (path / "header.json").open() as file:
        header = json.load(file)
    if (header["format"] not in (format_name, legacy_name)
            or header["version"] != format_version):
        raise ValueError(f"unsupported snapshot format in {path}")

    qpos = np.load(path / "qpos.npy", mmap_mode="r", allow_pickle=False)
    qvel = np.load(path / "qvel.npy", mmap_mode="r", allow_pickle=False)
    shape = (3, header["npart"])
    if qpos.shape != shape or qpos.dtype != np.uint32:
        raise ValueError(
            f"snapshot qpos has {qpos.shape}/{qpos.dtype}, "
            f"expected {shape}/uint32"
        )
    if qvel.shape != shape or qvel.dtype != np.int32:
        raise ValueError(
            f"snapshot qvel has {qvel.shape}/{qvel.dtype}, "
            f"expected {shape}/int32"
        )
    return qpos, qvel, header


def load_ids(path):
    """Return mmap-backed particle IDs from a native snapshot directory."""
    path = Path(path)
    with (path / "header.json").open() as file:
        header = json.load(file)
    pid_path = path / "pid.npy"
    if not pid_path.exists():
        raise FileNotFoundError(f"snapshot has no pid.npy: {path}")
    pid = np.load(pid_path, mmap_mode="r", allow_pickle=False)
    if pid.shape != (header["npart"],) or pid.dtype not in (np.uint32, np.uint64):
        raise ValueError(
            f"snapshot pid has {pid.shape}/{pid.dtype}, "
            f"expected ({header['npart']},)/uint32|uint64"
        )
    return pid


def save_halos(path, halos, cfg=None, a=1.0):
    """Atomically write ``halos`` (Halos) as HDF5 (default) or .npz."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"halo catalog already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".npz":
        building = path.with_name(path.stem + ".building.npz")
        np.savez_compressed(
            building,
            npart=halos.npart,
            m200c=halos.m200c,
            r200c=halos.r200c,
            vmax=halos.vmax,
            center=halos.center,
            aperture_mass=halos.aperture_mass,
            valid=halos.valid,
        )
        building.rename(path)
        return

    building = path.with_name(path.name + ".building")
    with h5py.File(building, "x") as file:
        head = file.create_group("Header")
        head.attrs["Format"] = halo_format_name
        head.attrs["Version"] = halo_format_version
        head.attrs["NumHalos"] = halos.n
        head.attrs["Time"] = a
        head.attrs["Redshift"] = 1.0 / a - 1.0
        head.attrs["LinkingLength_b"] = 0.2
        head.attrs["MinNpart"] = 20
        if cfg is not None:
            box = cfg.box_hmpc
            head.attrs["N"] = cfg.N
            head.attrs["BoxSize_Mpc_h"] = box
            head.attrs["Softening_Mpc_h"] = cfg.softening_dx * box / cfg.N
            head.attrs["SofteningLaw"] = cfg.softening_law
            head.attrs["Om0"] = cfg.Om0
            head.attrs["OmL"] = cfg.OmL
            head.attrs["Ob0"] = cfg.Ob0
            head.attrs["h"] = cfg.h
            head.attrs["sigma8"] = cfg.sigma8
            head.attrs["ns"] = cfg.ns
            head.attrs["w0"] = cfg.w0
            head.attrs["wa"] = cfg.wa
            head.attrs["transfer"] = cfg.transfer

        group = file.create_group("Halos")
        group.create_dataset("Npart", data=halos.npart)
        ds_m = group.create_dataset("M200c", data=halos.m200c)
        ds_m.attrs["units"] = "Msun/h"
        ds_r = group.create_dataset("R200c", data=halos.r200c)
        ds_r.attrs["units"] = "Mpc/h"
        ds_v = group.create_dataset("Vmax", data=halos.vmax)
        ds_v.attrs["units"] = "km/s"
        # Store vector/aperture columns per halo row: (nh, 3) and (nh, 4).
        ds_c = group.create_dataset(
            "Center", data=np.ascontiguousarray(halos.center.T))
        ds_c.attrs["units"] = "Mpc/h"
        ds_a = group.create_dataset(
            "ApertureMass", data=np.ascontiguousarray(halos.aperture_mass.T))
        ds_a.attrs["units"] = "Msun/h (1, 2, 4, 8 eps)"
        group.create_dataset("Valid", data=halos.valid)
    building.rename(path)


def load_halos(path):
    """Load a halo catalog written by ``save_halos`` (.hdf5/.h5 or .npz)."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return Halos(
                npart=data["npart"],
                m200c=data["m200c"],
                r200c=data["r200c"],
                vmax=data["vmax"],
                center=data["center"],
                aperture_mass=data["aperture_mass"],
                valid=data["valid"],
            )

    with h5py.File(path, "r") as file:
        if "Halos" not in file:
            raise ValueError(f"missing /Halos group in {path}")
        group = file["Halos"]
        return Halos(
            npart=group["Npart"][:],
            m200c=group["M200c"][:],
            r200c=group["R200c"][:],
            vmax=group["Vmax"][:],
            center=np.ascontiguousarray(group["Center"][:].T),
            aperture_mass=np.ascontiguousarray(group["ApertureMass"][:].T),
            valid=group["Valid"][:],
        )
