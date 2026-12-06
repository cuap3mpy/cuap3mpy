"""Host-streamed form of the resident local-timestep simulation.

``alist[k]`` and every drift, kick and transition weight come from the
same ``TimeSchedule`` as ``resident.ResidentSimulation``.  The global root PM is
evaluated by streaming the eight owned slices through one resident grid;
then each tile uploads its owned particles plus position-only ghosts and
evaluates the short-range and child-minus-root forces.

The host keeps one temporal byte per particle: bit 0 the deep tier,
bit 1 the fast and bit 2 the slow band tier.  Ghost tiers are zero
because ghosts are sources only; their impulses are discarded.  Each
tile's patch plan is kept on the host between nodes and refreshed every
``plan_reuse`` calls, as in the resident run: a plan rebuilt at every
node moves pairs between band and q8 between the halves of a fast or
deep kick (2026-10-23, N128: momentum drift 1.8e-5 rebuilt every node,
3.8e-6 kept).  When a tile plans anew, its previous plan's coverage
routes the fast in-half (``kick_band``).  A drift
ends each non-final node, followed by ownership migration, so the next
node sees exactly the positions used by the resident driver after its
leading drift.  At an output root node the node runs twice, as in the
resident driver: incoming halves without the drift, the snapshot from the
host store, then the outgoing halves with it.
"""

import cupy as cp

from ..core import Cosmology, LinearPower, Particles
from ..core import dither
from ..core.time_schedule import TimeSchedule
from ..forces import PatchPPGravity
from ..gravity.short_range.patch.plan import PatchPlan
from ..snapshot import save_output, zout_path
from .host import HostParticles, pack_tiers, unpack_tiers
from .root import RootPM
from .tile_force import TilePM
from .tiles import Tiles


def host_plan(plan):
    """A patch plan copied to host memory."""
    origins = {}
    for s in plan.origins:
        origins[s] = cp.asnumpy(plan.origins[s])
    return PatchPlan(origins, cp.asnumpy(plan.covered))


def device_plan(plan):
    """A host patch plan copied back to the device."""
    origins = {}
    for s in plan.origins:
        origins[s] = cp.asarray(plan.origins[s])
    return PatchPlan(origins, cp.asarray(plan.covered))


class StreamingSimulation:
    """Cosmological simulation with host-resident particles."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cosmo = Cosmology(cfg)
        self.Pk = LinearPower(cfg)
        self.schedule = TimeSchedule(cfg, self.cosmo, self.Pk)

        self.tiles = Tiles(cfg)
        self.root = RootPM(cfg, self.tiles)
        self.tile = TilePM(cfg, self.tiles)
        self.short = PatchPPGravity(self.tile.cfg)

        self.host = None
        self.dv = None
        self.bounds = None
        self.ghosts = None
        self.plans = [None for t in range(8)]   # host PatchPlan per tile
        self.h2d = cp.cuda.Stream(non_blocking=True)
        self.d2h = cp.cuda.Stream(non_blocking=True)

    def load(self, P, host=None):
        """Move ``P`` into tile-major host storage and build ghosts."""
        if host is None:
            has_id = P.pid is not None
            id_dtype = P.pid.dtype if has_id else cp.uint32
            host = HostParticles(P.n, ids=has_id, id_dtype=id_dtype)
            host.store(0, P.n, P.pos, P.vel, pid=P.pid)
        self.host = host
        self.dv = P.dv
        self.bounds, self.ghosts = self.tiles.decompose(host)

    def run(self, out=None):
        """Advance the transition-safe local r-RESPA ladder to a = 1,
        saving the ``cfg.zout`` snapshots as ``{out}_z{z:g}``."""
        host = self.host
        cosmo = self.cosmo
        schedule = self.schedule
        cosmo.a = schedule.alist[0]
        rho_deep = 0.0

        for k in range(schedule.nsteps + 1):
            dither.step = k
            pf = cosmo.poisson_factor()
            parts = (None,)
            if k in schedule.outputs:
                parts = (0, 1)
            for i in range(len(parts)):
                if parts[i] is not None:
                    schedule.half(k, parts[i])
                if k % schedule.m_root == 0:
                    self.root_solve(pf)
                next_deep = self.node(k, pf, drift=parts[i] != 0)
                if next_deep is not None:
                    rho_deep = next_deep
                if parts[i] == 0 and out is not None:
                    self.save(zout_path(out, schedule.outputs[k]))

            if k > 0 and (
                    k % self.cfg.output_every == 0
                    or k == schedule.nsteps):
                ndeep, nfast, nslow = host.tier_counts()
                print(f"Step {k:5d}, a={cosmo.a:.6f}, "
                      f"z={cosmo.z:.2f}, deep={ndeep}, fast={nfast}, "
                      f"slow={nslow}, rho_deep={rho_deep:.3f}",
                      flush=True)

            if k < schedule.nsteps:
                cosmo.a = schedule.alist[k + 1]

    def save(self, path):
        """Save the host particles at the current a (auto-dispatched)."""
        save_output(path, self.host.pos, self.host.vel, self.cfg,
                    self.cosmo.a, self.dv, pid=self.host.pid)
        print(f"snapshot a={self.cosmo.a:.6f} saved: {path}", flush=True)

    def root_solve(self, pf):
        """Deposit every owned slice and cut the root fields by tile."""
        host = self.host
        self.short.free()
        self.tile.free()
        self.root.clear()
        P = Particles(self.root.cfg)
        for t in range(8):
            lo = int(self.bounds[t])
            hi = int(self.bounds[t + 1])
            P.pos = host.upload_positions(lo, hi)
            P.n = hi - lo
            self.root.deposit(P)
        del P
        self.root.solve(pf)
        self.root.free()

    def node(self, k, pf, drift=True):
        """Kick node ``k`` tile by tile, then drift and migrate (not at
        the last node, nor when ``drift`` is off)."""
        host = self.host
        tiles = self.tiles
        schedule = self.schedule
        last = k == schedule.nsteps or not drift
        ratio = 1.0
        if not last:
            ratio = schedule.alist[k + 1] / schedule.alist[k]

        root_node = k % schedule.m_root == 0
        batches = []
        # The tile whose host.store is in flight on d2h: held until that
        # stream synchronizes, so the pool cannot free its arrays under it.
        storing = None
        uploaded = self.upload_tile(0)

        for t in range(8):
            lo = int(self.bounds[t])
            hi = int(self.bounds[t + 1])
            nowned = hi - lo
            P, deep, fast, slow, pid = self.build_tile(t, uploaded)
            del uploaded

            order = P.sort_by_cell()
            owned = order < nowned
            if pid is not None:
                pid = cp.take(pid, order[owned])
            if schedule.deep:
                deep = cp.take(deep, order)
                fast = cp.take(fast, order)
                slow = cp.take(slow, order)
            del order

            kept = None if self.plans[t] is None else device_plan(
                self.plans[t])
            route = self.short.route(P, k, kept)
            if route.plan is not kept:
                self.plans[t] = host_plan(route.plan)
            del kept
            rho_deep = self.short.kick_node(
                P, route, schedule, k, pf, deep, fast, slow)
            del route

            if root_node:
                self.short.free()
                self.d2h.synchronize()
                storing = None
                self.tile.kick(
                    P, self.root.blocks[t],
                    schedule.dt_root[k // schedule.m_root], pf)

            if t < 7:
                uploaded = self.upload_tile(t + 1)

            P.pos = tuple(q[owned] for q in P.pos)
            P.vel = tuple(q[owned] for q in P.vel)
            tier = None
            if schedule.deep:
                tier = pack_tiers(deep[owned], fast[owned], slow[owned])
            del deep, fast, slow
            P.n = nowned
            del owned

            if not last:
                P.drift(schedule.dt_drifts[k], ratio)
                owner, ghostbits = tiles.classify(P.pos)
                owner.get(out=host.owner[lo:hi])
                batches.append(tiles.ghost_copies(P.pos, ghostbits))
                del owner, ghostbits

            self.d2h.synchronize()
            ready = cp.cuda.Event()
            ready.record()
            self.d2h.wait_event(ready)
            host.store(
                lo, hi, P.pos, P.vel, stream=self.d2h, tier=tier, pid=pid)
            storing = (P, tier, pid)
            del P, pid

        self.d2h.synchronize()
        storing = None
        if not last:
            self.bounds, self.ghosts = tiles.migrate(host, batches)
            self.dv *= ratio
        return rho_deep

    def upload_tile(self, t):
        """Start one owned slice on the host-to-device stream."""
        lo = int(self.bounds[t])
        hi = int(self.bounds[t + 1])
        compute_done = cp.cuda.Event()
        compute_done.record()
        self.h2d.wait_event(compute_done)
        pos, vel, tier, pid = self.host.upload(lo, hi, self.h2d)
        upload_done = cp.cuda.Event()
        upload_done.record(self.h2d)
        return pos, vel, tier, pid, upload_done

    def build_tile(self, t, uploaded):
        """Join one owned slice to its position-only ghost sources."""
        pos, vel, tier, pid, upload_done = uploaded
        cp.cuda.get_current_stream().wait_event(upload_done)
        ghosts = self.ghosts[t]
        nghost = ghosts[0].size

        P = Particles(self.cfg)
        P.corner = self.tiles.corner(t)
        P.pos = tuple(cp.concatenate((pos[comp], cp.asarray(ghosts[comp])))
                      for comp in range(3))
        P.vel = tuple(cp.concatenate((
            vel[comp], cp.zeros(nghost, dtype=cp.int32)))
            for comp in range(3))
        P.n = P.pos[0].size
        P.dv = self.dv

        if not self.schedule.deep:
            return P, None, None, None, pid
        deep, fast, slow = unpack_tiers(tier, nghost)
        return P, deep, fast, slow, pid
