"""Resident cosmological N-body driver.

``alist[k]`` are the scale-factor nodes a_k.  ``TimeSchedule`` chooses
the 211 or 422/421 ladder (root PM / middle / fine cadence in nodes)
and supplies every drift, kick and tier-transition weight.

The deep tier changes only at normal nodes.  At a change, the fine
kick combines the incoming half from the old tier with the outgoing
half from the new tier, so a particle crossing a cadence boundary
neither loses nor duplicates an impulse.

With the deep tier on, the band pairs run three more tiers the same way
(``TimeSchedule.band_targets``): ``fast`` every node, changing at normal
nodes; ``slow`` every root node, changing at root nodes; everyone else
every normal node.

At an output root node (``schedule.outputs``) the node's kicks run twice:
the incoming halves bring every velocity to a_k, the snapshot is saved to
``zout_path(out, z)`` (Gadget HDF5 if ``out`` ends in ``.hdf5``/``.h5``,
else a fixed-point directory), then the outgoing halves.  The tier codes
need nothing extra: the second pass re-encodes from the committed tiers,
and its incoming weights are zero.
"""

import cupy as cp

from .core import Cosmology, LinearPower, Particles
from .core import dither
from .core.time_schedule import TimeSchedule
from .forces import PatchPPGravity, PMGravity
from .snapshot import save_output, zout_path


class ResidentSimulation:
    """Single-GPU resident cosmological simulation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cosmo = Cosmology(cfg)
        self.Pk = LinearPower(cfg)
        self.schedule = TimeSchedule(cfg, self.cosmo, self.Pk)
        self.P = Particles(cfg)
        self.pm = PMGravity(cfg)
        self.short = PatchPPGravity(cfg)

    def run(self, out=None):
        """Advance the transition-safe local r-RESPA ladder to a = 1,
        saving the ``cfg.zout`` snapshots beside ``out``."""
        P = self.P
        pm = self.pm
        short = self.short
        cosmo = self.cosmo
        schedule = self.schedule

        deep = None
        fast = None
        slow = None
        if schedule.deep:
            deep = cp.zeros(P.n, dtype=cp.uint8)
            fast = cp.zeros(P.n, dtype=cp.uint8)
            slow = cp.zeros(P.n, dtype=cp.uint8)
        rho_deep = 0.0
        plan = None

        P.sort_by_cell()
        for k in range(schedule.nsteps + 1):
            if k > 0:
                P.drift(
                    schedule.dt_drifts[k - 1],
                    schedule.alist[k] / schedule.alist[k - 1])
                cosmo.a = schedule.alist[k]
                order = P.sort_by_cell()
                if schedule.deep:
                    deep = cp.take(deep, order)
                    fast = cp.take(fast, order)
                    slow = cp.take(slow, order)
                del order

            dither.step = k
            pf = cosmo.poisson_factor()
            parts = (None,)
            if k in schedule.outputs:
                parts = (0, 1)
            for i in range(len(parts)):
                if parts[i] is not None:
                    schedule.half(k, parts[i])
                route = short.route(P, k, plan)
                plan = route.plan
                next_deep = short.kick_node(
                    P, route, schedule, k, pf, deep, fast, slow)
                if next_deep is not None:
                    rho_deep = next_deep
                if k % schedule.m_root == 0:
                    # The cell lists (~3.7 GiB at N=512) and the cached
                    # patch FFT plans' work areas are live memory: drop
                    # them before the PM grids (16.2 GiB live at the PM,
                    # L100 N512).
                    del route
                    short.free()
                    cp.fft.config.get_plan_cache().clear()
                    pm.kick(P, schedule.dt_root[k // schedule.m_root], pf)
                    pm.free()
                if parts[i] == 0 and out is not None:
                    self.save(zout_path(out, schedule.outputs[k]))

            if k > 0 and (
                    k % self.cfg.output_every == 0
                    or k == schedule.nsteps):
                ndeep = 0
                nfast = 0
                nslow = 0
                if schedule.deep:
                    ndeep = int(cp.count_nonzero(deep))
                    nfast = int(cp.count_nonzero(fast))
                    nslow = int(cp.count_nonzero(slow))
                print(f"Step {k:5d}, a={cosmo.a:.6f}, "
                      f"z={cosmo.z:.2f}, deep={ndeep}, fast={nfast}, "
                      f"slow={nslow}, rho_deep={rho_deep:.3f}",
                      flush=True)

    def save(self, path):
        """Save the resident particles at the current a (auto-dispatched)."""
        P = self.P
        qpos = (cp.asnumpy(P.pos[0]), cp.asnumpy(P.pos[1]),
                cp.asnumpy(P.pos[2]))
        qvel = (cp.asnumpy(P.vel[0]), cp.asnumpy(P.vel[1]),
                cp.asnumpy(P.vel[2]))
        pid = None if P.pid is None else cp.asnumpy(P.pid)
        save_output(path, qpos, qvel, self.cfg, self.cosmo.a, P.dv, pid=pid)
        print(f"snapshot a={self.cosmo.a:.6f} saved: {path}", flush=True)
