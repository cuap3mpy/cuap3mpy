"""Host-resident particle store: the streaming twin of ``core.Particles``.

The six phase-space arrays, one packed uint8 temporal tier and tile owner
use 26 B per particle in page-locked host memory.  Storage is tile-major:
tile t owns the contiguous slice ``bounds[t]:bounds[t+1]`` (see ``tiles``),
so a tile uploads as one slice; ``move`` repairs that order after a
drift.  The GPU sees one slice at a time: ``upload`` returns device
tuples for ``[lo, hi)``, ``store`` writes them back.  The order within
a tile's slice is free -- a tile stores its particles back cell-sorted.
"""

import cupy as cp
import numpy as np

from ..core.pinned import pinned


class HostParticles:
    """Pinned positions, velocities, temporal tiers, tile owner and optional IDs."""

    def __init__(self, n, ids=False, id_dtype=np.uint32):
        self.n = n
        self.pos = tuple(pinned(n, np.uint32) for comp in range(3))
        self.vel = tuple(pinned(n, np.int32) for comp in range(3))
        self.tier = pinned(n, np.uint8)
        self.tier[:] = 0
        self.owner = pinned(n, np.uint8)
        self.pid = pinned(n, id_dtype) if ids else None

    def upload(self, lo, hi, stream=None):
        """Device phase-space, temporal tiers and optional IDs of the slice.
        On ``stream`` the copies are asynchronous (the store is pinned):
        the caller waits for the stream before reading them."""
        pos = self.upload_positions(lo, hi, stream)
        vel = tuple(cp.empty(hi - lo, dtype=cp.int32) for comp in range(3))
        for comp in range(3):
            vel[comp].set(self.vel[comp][lo:hi], stream=stream)
        tier = cp.empty(hi - lo, dtype=cp.uint8)
        tier.set(self.tier[lo:hi], stream=stream)
        pid = None
        if self.pid is not None:
            pid = cp.empty(hi - lo, dtype=self.pid.dtype)
            pid.set(self.pid[lo:hi], stream=stream)
        return pos, vel, tier, pid

    def upload_positions(self, lo, hi, stream=None):
        """Device positions of one slice, without the velocity arrays."""
        pos = tuple(cp.empty(hi - lo, dtype=cp.uint32) for comp in range(3))
        for comp in range(3):
            pos[comp].set(self.pos[comp][lo:hi], stream=stream)
        return pos

    def store(self, lo, hi, pos, vel, stream=None, tier=None, pid=None):
        """Write one device slice, asynchronously on ``stream``."""
        for comp in range(3):
            if stream is None:
                pos[comp].get(out=self.pos[comp][lo:hi])
                vel[comp].get(out=self.vel[comp][lo:hi])
            else:
                pos[comp].get(out=self.pos[comp][lo:hi], stream=stream,
                              blocking=False)
                vel[comp].get(out=self.vel[comp][lo:hi], stream=stream,
                              blocking=False)
        if tier is not None:
            if stream is None:
                tier.get(out=self.tier[lo:hi])
            else:
                tier.get(out=self.tier[lo:hi], stream=stream,
                         blocking=False)
        if pid is not None:
            if stream is None:
                pid.get(out=self.pid[lo:hi])
            else:
                pid.get(out=self.pid[lo:hi], stream=stream,
                        blocking=False)

    def move(self, src, dst):
        """Copy the records at host indices ``src`` to ``dst``.

        NumPy evaluates the right-hand gather completely before the
        scatter, so ``src`` and ``dst`` may overlap arbitrarily -- a
        full permutation of the misplaced records goes through in one
        call per array.
        """
        fields = self.pos + self.vel + (self.tier,)
        if self.pid is not None:
            fields = fields + (self.pid,)
        for q in fields:
            q[dst] = q[src]

    def tier_counts(self):
        """Particle counts in the (deep, fast, slow) tiers."""
        return (
            int(np.count_nonzero(self.tier & 1)),
            int(np.count_nonzero(self.tier & 2)),
            int(np.count_nonzero(self.tier & 4)),
        )


def pack_tiers(deep, fast, slow):
    """Pack three 0/1 device tier arrays into bits 0, 1, 2 of one byte."""
    return deep | (fast << 1) | (slow << 2)


def unpack_tiers(tier, nghost):
    """Unpack bits 0, 1, 2 into (deep, fast, slow), zero-padded for ghosts."""
    ghost = cp.zeros(nghost, dtype=cp.uint8)
    return (
        cp.concatenate((tier & 1, ghost)),
        cp.concatenate(((tier >> 1) & 1, ghost)),
        cp.concatenate(((tier >> 2) & 1, ghost)),
    )
