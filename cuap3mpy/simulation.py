"""One call from cosmological parameters to z = 0 particles and halos.

    sim = Simulation(N=512, box=350.0, Om0=0.3, sigma8=0.8, seed=42)
    sim = Simulation(music="IC.hdf5")        # MUSIC / Gadget HDF5 IC
    sim.run("snap.hdf5")                     # writes zout + final snap.hdf5

    sim.P.pos      (3, n) float32  comoving positions in [0, box), Mpc/h
    sim.P.vel      (3, n) float32  peculiar velocities at z = 0, km/s
    sim.P.id       (n,) uint32/64  persistent particle IDs (when ids=True)
    sim.halos      FoF(b = 0.2) groups of >= 20 particles (Halos)
    sim.power_spectrum(512)        (k, P, nmodes) in h/Mpc and (Mpc/h)^3
    sim.save(path)                 .hdf5/.h5 -> Gadget HDF5, else directory
    sim.save_halos("halos.hdf5")   FoF halo catalog (.hdf5/.h5 or .npz)

``N`` is both the particle lattice (N^3 particles) and the root PM grid;
``box`` is in Mpc/h; ``softening`` is the nominal eps in root cells.
``transfer`` selects ``"eh98"``, ``"camb"`` or ``"class"``; ``w0`` and
``wa`` set CPL dark energy; ``ic`` selects ``"gaussian"``, ``"fixed"``,
``"inverted"`` or ``"fixed_inverted"``; ``zout`` lists intermediate
snapshot redshifts written beside ``out`` during ``sim.run(out)``;
``ids=True`` carries persistent particle IDs across steps (Lagrangian
lattice ``(ix * N + iy) * N + iz`` for 2LPT, or ``PartType1/ParticleIDs``
from ``music``).  With ``music`` the box, N, Om0, OmL, h and z_init come
from the file header.

``streaming=False`` keeps every particle on the GPU (L100N512 peaks near
16 GiB live under MemoryAsyncPool).  ``streaming=True`` keeps them in
pinned host memory (26 B/particle, 30 B with ``ids=True``) and streams
eight tiles through the card -- the N = 1008 path.  The default
``"auto"`` goes resident while ``20 GB * (N / 512)^3`` fits the card's
memory.  Both drivers take the same steps; streaming halos come from
``halos.slab``.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np

from .core import Config, Cosmology, LinearPower, Particles
from .core.cosmology import rho_crit_h2
from .halos import HaloCatalog, SlabHaloCatalog
from .ic import init_lattice_lpt
from .ic.gadget import build_simulation_from_gadget_ic
from .power import power_spectrum
from .resident import ResidentSimulation
from .snapshot import Halos, save_gadget, save_halos, save_output
from .streaming.sim import StreamingSimulation

chunk = 1 << 24          # particles decoded per host pass
slab_cells = 64          # slab FoF width in lattice cells (N = 1008 runs)
batch_members = 1 << 24  # slab FoF members measured per GPU batch
# GPU budget of a resident run: 20 GB at N = 512, scaled as N^3
# (L100N512 under MemoryAsyncPool peaks at 16.0 GiB live, 2026-12-01).
resident_gb_512 = 20.0


@dataclass
class ParticleData:
    pos: np.ndarray              # (3, n) float32 comoving position, Mpc/h
    vel: np.ndarray              # (3, n) float32 peculiar velocity, km/s
    id: np.ndarray = None        # (n,) uint32/uint64 particle ID when ids=True

    @property
    def n(self):
        return self.pos.shape[1]


class Simulation:
    """Initial conditions, N-body run to z = 0, then optional halo finding."""

    def __init__(self, N=512, box=350.0, Om0=0.3, OmL=0.7, Ob0=0.048,
                 h=0.7, sigma8=0.8, ns=0.96, z_init=99.0, seed=42,
                 transfer="eh98", Tcmb=2.725, Neff=3.044,
                 w0=-1.0, wa=0.0, ic="gaussian", zout=(), ids=False,
                 softening=0.05, softening_law="gadget_spline",
                 streaming="auto", music=None):
        self.P = None
        self.halos = None
        self.pid = None
        if music is not None:
            resident = build_simulation_from_gadget_ic(
                ResidentSimulation, music, verbose=True,
                softening_dx=softening, softening_law=softening_law,
                transfer=transfer, Tcmb=Tcmb, Neff=Neff,
                w0=w0, wa=wa, zout=tuple(zout), ids=ids)
            self.cfg = resident.cfg
            if streaming == "auto":
                streaming = needs_streaming(self.cfg.N)
            self.streaming = streaming
            if streaming:
                self.driver = StreamingSimulation(self.cfg)
                self.driver.load(resident.P)
                del resident
                cp.fft.config.get_plan_cache().clear()
            else:
                self.driver = resident
            return

        # Config lengths are ckpc: box_size = box [Mpc/h] * 1000 / h.
        self.cfg = Config(
            N=N, Np=N, box_size=box * 1000.0 / h, cosmology=True,
            Om0=Om0, OmL=OmL, Ob0=Ob0, h=h, sigma8=sigma8, ns=ns,
            a_init=1.0 / (1.0 + z_init),
            transfer=transfer, Tcmb=Tcmb, Neff=Neff, w0=w0, wa=wa,
            zout=tuple(zout), ids=ids,
            softening_dx=softening, softening_law=softening_law)
        if streaming == "auto":
            streaming = needs_streaming(N)
        self.streaming = streaming
        fixed = "fixed" in ic
        inverted = "inverted" in ic
        if streaming:
            # IC before the driver: the root and tile grids are resident
            # from construction on, and the IC spectra need the card.
            P = Particles(self.cfg)
            host = init_lattice_lpt(
                P, Cosmology(self.cfg), LinearPower(self.cfg), seed=seed,
                host=True, fixed=fixed, inverted=inverted)
            self.driver = StreamingSimulation(self.cfg)
            self.driver.load(P, host)
        else:
            self.driver = ResidentSimulation(self.cfg)
            init_lattice_lpt(
                self.driver.P, self.driver.cosmo, self.driver.Pk, seed=seed,
                fixed=fixed, inverted=inverted)

    @property
    def box(self):
        """Comoving box size in Mpc/h."""
        return self.cfg.box_hmpc

    def run(self, out=None, halos=True):
        """Integrate to a = 1.  When ``out`` is given, ``zout`` snapshots are
        saved beside ``out`` and the z = 0 snapshot is saved to ``out``.
        Set ``halos=False`` to skip FoF halo finding."""
        self.driver.run(out)
        cp.cuda.Device().synchronize()
        self.a = self.driver.cosmo.a

        # Keep the fixed-point state on the host and release the solver,
        # so halo finding has the whole card.
        if self.streaming:
            self.qpos = self.driver.host.pos
            self.qvel = self.driver.host.vel
            self.pid = self.driver.host.pid
            self.dv = self.driver.dv
        else:
            P = self.driver.P
            self.qpos = (cp.asnumpy(P.pos[0]), cp.asnumpy(P.pos[1]),
                         cp.asnumpy(P.pos[2]))
            self.qvel = (cp.asnumpy(P.vel[0]), cp.asnumpy(P.vel[1]),
                         cp.asnumpy(P.vel[2]))
            self.pid = None if P.pid is None else cp.asnumpy(P.pid)
            self.dv = P.dv
            del P
        self.driver = None
        cp.fft.config.get_plan_cache().clear()

        if out is not None:
            self.save(out)
            print(f"snapshot a={self.a:.6f} saved: {out}", flush=True)

        self.P = decode(self.qpos, self.qvel, self.box, self.dv, self.pid)
        if halos:
            self.halos = self.find_halos()

    def find_halos(self):
        """FoF(b = 0.2) halos of ``self.P`` with their z = 0 properties."""
        self.halos = find_halos(
            self.P.pos, self.box, Om0=self.cfg.Om0,
            softening=self.cfg.softening_dx, streaming=self.streaming)
        return self.halos

    def power_spectrum(self, nmesh=None):
        """Matter power spectrum ``(k, P, nmodes)`` of ``self.P``."""
        if nmesh is None:
            nmesh = self.cfg.N
        return power_spectrum(self.P.pos, self.box, nmesh)

    def save(self, path):
        """Save z = 0 particles (.hdf5/.h5 -> Gadget HDF5, else directory)."""
        save_output(path, self.qpos, self.qvel, self.cfg, self.a, self.dv,
                    pid=self.pid)

    def save_gadget(self, path):
        """Write a single-precision Gadget HDF5 file (after ``run``)."""
        save_gadget(path, self.qpos, self.qvel, self.cfg, self.a, self.dv,
                    pid=self.pid)

    def save_halos(self, path):
        """Save ``self.halos`` as HDF5 (default) or .npz (after ``run``)."""
        if self.halos is None:
            self.find_halos()
        save_halos(path, self.halos, self.cfg, self.a)


def find_halos(pos, box, Om0=0.3, softening=0.05, streaming="auto"):
    """FoF(b = 0.2, >= 20 particles) halo catalog of ``pos`` (3, n) [Mpc/h]."""
    n = pos.shape[1]
    N = round(n ** (1.0 / 3.0))
    mp = rho_crit_h2 * Om0 * box**3 / n     # Msun/h
    eps = softening * box / N               # Mpc/h
    if streaming == "auto":
        streaming = needs_streaming(N)
    if streaming:
        result = SlabHaloCatalog(
            np.asarray(pos), box, mp, eps, slab_cells, batch_members
        ).measure()
        return Halos(
            npart=result["np"], m200c=result["mass"],
            r200c=result["rvir"], vmax=result["vmax"],
            center=np.stack((result["x"], result["y"], result["z"])),
            aperture_mass=np.stack((
                result["m_eps"], result["m_2eps"],
                result["m_4eps"], result["m_8eps"])),
            valid=result["valid"])

    cat = HaloCatalog(cp.asarray(pos), box, mp, eps)
    halos = Halos(
        npart=cp.asnumpy(cat.particle_count),
        m200c=cp.asnumpy(cat.m200c), r200c=cp.asnumpy(cat.r200c),
        vmax=cp.asnumpy(cat.vmax), center=cp.asnumpy(cat.center),
        aperture_mass=cp.asnumpy(cat.aperture_mass),
        valid=cp.asnumpy(cat.valid))
    del cat
    return halos


def needs_streaming(N):
    """True when a resident N^3 run would exceed this GPU's memory."""
    total = cp.cuda.Device().mem_info[1]
    need = resident_gb_512 * 1.0e9 * (N / 512.0)**3
    mode = "resident"
    if need > total:
        mode = "streaming"
    print(f"N={N}: resident run needs ~{need / 1e9:.1f} GB, "
          f"GPU has {total / 1e9:.1f} GB -> {mode}", flush=True)
    return need > total


def decode(qpos, qvel, box, dv, pid=None):
    """Fixed-point host state -> float32 positions (Mpc/h) and velocities.

    ``x = (q + 0.5) box / 2^32`` and ``v = q dv``; at a = 1 the code
    velocity a v_pec is the peculiar velocity in km/s.
    """
    n = qpos[0].size
    pos = np.empty((3, n), dtype=np.float32)
    vel = np.empty((3, n), dtype=np.float32)
    for c in range(3):
        for p0 in range(0, n, chunk):
            p1 = min(p0 + chunk, n)
            x = pos[c, p0:p1]
            x[:] = (qpos[c][p0:p1] + 0.5) * (box / 2.0**32)
            # float32 rounds the last quanta below box up to box itself.
            x[x >= np.float32(box)] = 0.0
            vel[c, p0:p1] = qvel[c][p0:p1] * dv
    return ParticleData(pos, vel, pid)
