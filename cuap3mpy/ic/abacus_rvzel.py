"""Exchange headerless Abacus RVZel particles with production DevCode.

``zel = (i, j, k)`` is Abacus's corner lattice ``(i/N, j/N, k/N)``;
``disp`` is the periodic displacement from it.  IC input files are
``ic_0 ... ic_(cpd-1)`` in ``[x, y, z]`` order.  The writer uses Mpc/h
for ``disp`` and peculiar km/s for ``vel``; the matching Abacus choices
are ``ICPositionRange = BoxSize`` and ``ICVelocity2Displacement = -1``.
"""

import math
import re
from pathlib import Path

import numpy as np


RVZEL_DTYPE = np.dtype(
    {
        "names": ("zel", "disp", "vel"),
        "formats": (("<u2", 3), ("<f4", 3), ("<f4", 3)),
        "offsets": (0, 8, 20),
        "itemsize": 32,
    }
)

SLAB_RE = re.compile(r"\.slab(\d+)\.")


def write_abacus_lattice_rvzel(directory, P, host, cpd):
    """Write an EDS lattice 2LPT host store as Abacus RVZel IC slabs.

    The store must come directly from ``init_lattice_lpt(..., host=True)``:
    its octant-major order still carries the Lagrangian lattice identity.
    One reusable x-plane is the only output scratch (32 N**2 bytes).
    """
    cfg = P.cfg
    N = cfg.Np
    half = N // 2
    nplane = half**2
    noctant = half**3
    v2kms = P.dv / cfg.a_init
    span = 2.0**32

    directory = Path(directory)
    directory.mkdir(parents=True)

    lattice = np.arange(N, dtype=np.uint16)
    u0 = np.arange(N, dtype=np.float64) / N
    records = np.zeros((N, N), dtype=RVZEL_DTYPE)
    records["zel"][:, :, 1] = lattice[:, None]
    records["zel"][:, :, 2] = lattice[None, :]

    for k in range(cpd):
        x0 = k * N // cpd
        x1 = (k + 1) * N // cpd
        path = directory / f"ic_{k}"
        with path.open("xb") as file:
            for i in range(x0, x1):
                records["zel"][:, :, 0] = i

                bx = i // half
                ix = i % half
                for by in range(2):
                    y0 = by * half
                    y1 = y0 + half
                    for bz in range(2):
                        z0 = bz * half
                        z1 = z0 + half
                        o = bx + 2 * by + 4 * bz
                        p0 = o * noctant + ix * nplane
                        p1 = p0 + nplane
                        block = records[y0:y1, z0:z1]

                        for axis in range(3):
                            q = host.pos[axis][p0:p1].reshape(half, half)
                            u = (q.astype(np.float64) + 0.5) / span
                            if axis == 0:
                                du = u - i / N
                            elif axis == 1:
                                du = u - u0[y0:y1, None]
                            else:
                                du = u - u0[None, z0:z1]
                            du -= np.floor(du + 0.5)
                            block["disp"][:, :, axis] = du * cfg.box_hmpc

                            q = host.vel[axis][p0:p1].reshape(half, half)
                            block["vel"][:, :, axis] = q * v2kms

                records.tofile(file)
        print(
            f"Abacus RVZel slab {k + 1}/{cpd}: "
            f"x=[{x0},{x1}), {path}",
            flush=True,
        )


def reslab_abacus_rvzel(source, directory, N, cpd):
    """Copy an RVZel lattice IC into a different number of x-slabs.

    Records and x-plane order are unchanged.  One x-plane is the only
    scratch, so an N=1008 conversion uses about 31 MiB of host memory.
    """
    source = Path(source)
    files = []
    for path in source.glob("ic_*"):
        files.append(path)

    def slab_number(path):
        number = path.name[3:]
        if not number.isdigit():
            raise ValueError(f"cannot extract slab number from {path.name}")
        return int(number)

    files.sort(key=slab_number)
    if not files:
        raise FileNotFoundError(f"no RVZel IC slabs found in {source}")

    planebytes = N**2 * RVZEL_DTYPE.itemsize
    total = 0
    for i in range(len(files)):
        path = files[i]
        if slab_number(path) != i:
            raise ValueError("RVZel IC slab numbers must be contiguous from zero")
        size = path.stat().st_size
        if size % planebytes:
            raise ValueError(f"{path} does not contain whole x-planes")
        total += size
    if total != N * planebytes:
        raise ValueError(f"RVZel IC has {total} bytes, expected {N * planebytes}")

    directory = Path(directory)
    directory.mkdir(parents=True)
    k = 0
    x = 0
    x1 = N // cpd
    output = (directory / "ic_0").open("xb")
    try:
        for path in files:
            with path.open("rb") as source_file:
                while True:
                    plane = source_file.read(planebytes)
                    if not plane:
                        break
                    if x == x1:
                        output.close()
                        k += 1
                        x1 = (k + 1) * N // cpd
                        output = (directory / f"ic_{k}").open("xb")
                    output.write(plane)
                    x += 1
    finally:
        output.close()

    print(
        f"Abacus RVZel: {len(files)} input slabs -> {cpd} output slabs, "
        f"N={N}, {directory}",
        flush=True,
    )


def rvzel_slabs(directory):
    directory = Path(directory)
    files = []
    for path in directory.glob("*.field_pack9.dat"):
        if "_pids" not in path.name:
            files.append(path)

    def slab_number(path):
        match = SLAB_RE.search(path.name)
        if match is None:
            raise ValueError(f"cannot extract slab number from {path.name}")
        return int(match.group(1))

    files.sort(key=slab_number)
    if not files:
        raise FileNotFoundError(f"no headerless RVZel slabs found in {directory}")
    for index in range(len(files)):
        if slab_number(files[index]) != index:
            raise ValueError("RVZel slab numbers must be contiguous from zero")
    for path in files:
        if path.stat().st_size % RVZEL_DTYPE.itemsize:
            raise ValueError(f"{path} is not a headerless 32-byte RVZel slab")
    return files


def read_abacus_post2lpt_rvzel(
    directory,
    *,
    nside,
    box_hmpc,
    h,
    a_init,
    Om0,
    OmL,
    expected_slabs=None,
    verbose=False,
):
    """Read a post-2LPT RVZel time slice and return DevCode arrays.

    Abacus time-slice RVZel stores displacement and velocity in unit-box
    coordinates.  DevCode positions are ckpc and its canonical velocity is
    ``p = a**2 dx/dt = a * v_pec`` in km/s.
    """
    files = rvzel_slabs(directory)
    if expected_slabs is not None and len(files) != expected_slabs:
        raise ValueError(
            f"RVZel has {len(files)} slabs, expected {expected_slabs}")

    counts = np.empty(len(files), dtype=np.int64)
    for index in range(len(files)):
        counts[index] = files[index].stat().st_size // RVZEL_DTYPE.itemsize
    total = int(counts.sum())
    expected = nside**3
    if total != expected:
        raise ValueError(f"RVZel has {total} particles, expected {expected}")

    box_code = box_hmpc * 1000.0 / h
    # Deliberately inline (not Cosmology.E): keeps the curvature term
    # (1 - Om0 - OmL) / a**2, which the flat production background omits.
    expansion = math.sqrt(
        Om0 / a_init**3
        + (1.0 - Om0 - OmL) / a_init**2
        + OmL
    )
    velocity_factor = box_hmpc * 100.0 * a_init**2 * expansion

    position = (np.empty(total, dtype=np.float64),
                np.empty(total, dtype=np.float64),
                np.empty(total, dtype=np.float64))
    velocity = (np.empty(total, dtype=np.float64),
                np.empty(total, dtype=np.float64),
                np.empty(total, dtype=np.float64))
    seen = np.zeros(total, dtype=np.bool_)

    offset = 0
    for slab_index in range(len(files)):
        path = files[slab_index]
        raw = np.fromfile(path, dtype=RVZEL_DTYPE)
        zel = raw["zel"].astype(np.int64)
        if np.any(zel < 0) or np.any(zel >= nside):
            raise ValueError(f"Lagrangian index outside [0,{nside}) in {path}")
        pid = (zel[:, 0] * nside + zel[:, 1]) * nside + zel[:, 2]
        if np.unique(pid).size != pid.size or np.any(seen[pid]):
            raise ValueError(f"duplicate Lagrangian particle ID in {path}")
        seen[pid] = True

        stop = offset + raw.size
        disp = raw["disp"].astype(np.float64)
        vel = raw["vel"].astype(np.float64)
        if not np.isfinite(disp).all() or not np.isfinite(vel).all():
            raise ValueError(f"non-finite RVZel value in {path}")
        for axis in range(3):
            position[axis][offset:stop] = np.remainder(
                zel[:, axis] / nside + disp[:, axis], 1.0
            ) * box_code
            velocity[axis][offset:stop] = vel[:, axis] * velocity_factor
        offset = stop

    if offset != total or not seen.all():
        raise ValueError("RVZel particle-ID coverage is incomplete")
    del seen

    if verbose:
        vrms2 = 0.0
        for axis in range(3):
            vrms2 += float(np.mean(velocity[axis] * velocity[axis]))
        vrms = math.sqrt(vrms2)
        print(
            "Abacus post-2LPT RVZel: %d slabs, N=%d^3, "
            "box=%.1f ckpc (%.1f Mpc/h), a=%.6f, |p|rms=%.6g km/s"
            % (len(files), nside, box_code, box_hmpc, a_init, vrms),
            flush=True,
        )
    return position, velocity


def build_simulation_from_abacus_rvzel(
    simulation_class,
    directory,
    *,
    nside=512,
    box_hmpc=350.0,
    h=0.7,
    a_init=0.01,
    Om0=0.3,
    OmL=0.7,
    Ob0=0.048,
    sigma8=0.82,
    ns=0.96,
    expected_slabs=135,
    verbose=False,
    **config_overrides,
):
    """Construct the requested production simulation from post-2LPT RVZel."""
    from ..core import Config

    position, velocity = read_abacus_post2lpt_rvzel(
        directory,
        nside=nside,
        box_hmpc=box_hmpc,
        h=h,
        a_init=a_init,
        Om0=Om0,
        OmL=OmL,
        expected_slabs=expected_slabs,
        verbose=verbose,
    )
    config = dict(
        N=nside,
        box_size=box_hmpc * 1000.0 / h,
        Np=nside,
        cosmology=True,
        Om0=Om0,
        OmL=OmL,
        Ob0=Ob0,
        h=h,
        sigma8=sigma8,
        ns=ns,
        a_init=a_init,
    )
    config.update(config_overrides)
    sim = simulation_class(Config(**config))
    sim.P.load(
        position[0], position[1], position[2],
        velocity[0], velocity[1], velocity[2])
    del position, velocity
    return sim
