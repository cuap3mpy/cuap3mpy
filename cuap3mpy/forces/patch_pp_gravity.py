"""Short-range gravity: patches, cores, routed direct pairs.

Density-dependent work split inside the 1.5 dx handoff: planned dense
patches evaluate covered <-> covered interactions on the patch fine
mesh (``patch.solver``); inside them, cells whose occupancy clears
``cfg.core_fft_threshold`` get the core stage (``core.solver``),
whose fitted core table supplies a fixed smooth q32 split.  The directed pair kernel supplies the
rest: the full band table for pairs with an uncovered end, the
q8 refund for covered pairs, and the physical-minus-smooth delta for
core-selected pairs.  When nothing
triggers, all pairs take the band table directly.

The ladder splits the five components over two rungs.  Fine entries
apply the q8 refund, core FFT and core-delta pairs; middle entries apply
the band pairs and patch FFT.  All entries consume one ``Route`` built at
the current positions, so every launch uses the same physical pair
classification.  Deep-tier and transition entries change only the
TARGET cadence of the fine impulse, not the source field or pair
routing.

The patch plan refreshes every ``plan_reuse`` nodes, and the core
selection follows the current occupancy each call: the mask only routes
work, so a stale plan remains a CORRECT force decomposition — only its
economics drift.  The caller holds the previous plan of each sub-box
and passes it back to ``route``.
"""

import cupy as cp

from ..gravity.short_range.cell_list import build_cell_list, build_subcell_list
from ..gravity.short_range.core import CoreSolver
from ..gravity.short_range.pairs import (
    PairSolver, load_table, q8_table, softening_delta_table)
from ..gravity.short_range.patch import PatchSolver, build_plan

plan_reuse = 8


class Route:
    """One node's force decomposition at the current positions."""

    def __init__(self, cells, plan, mask, selected, subcells, before=None):
        self.cells = cells
        self.plan = plan
        self.mask = mask
        self.selected = selected
        self.subcells = subcells
        self.before = before


class PatchPPGravity:
    """Patch FFT, core FFT, and routed pairs, as leapfrog kicks."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.patch = PatchSolver(cfg)
        self.core = CoreSolver(cfg)
        band = load_table(cfg)
        delta = softening_delta_table(cfg)
        self.core_cutoff = delta.r_max_dx
        self.pairs = PairSolver(
            band, q8_table(band), delta)

    def route(self, P, k=0, previous=None):
        """Classify the current (cell-sorted) positions: the cell
        list, the patch plan (refreshed every ``plan_reuse`` nodes),
        the core selection and its subcell list."""
        cfg = self.cfg
        cells = build_cell_list(P, cfg.N)

        before = None
        if previous is None or k % plan_reuse == 0:
            plan = build_plan(cells, cfg.patch_trigger_rho)
            if previous is not None:
                before = previous.covered
        else:
            plan = previous

        if plan.n == 0:
            return Route(cells, plan, None, None, None, before)
        mask = plan.covered
        selected = self.core.select(cells, mask)
        subcells = None
        if selected.size:
            mask = mask.copy()
            mask[selected] = 2
            subcells = build_subcell_list(cells, selected, self.core_cutoff)
        return Route(cells, plan, mask, selected, subcells, before)

    def kick_node(self, P, route, schedule, k, pf, deep, fast, slow):
        """Every short-range kick of node ``k`` on the schedule's ladder;
        returns rho_deep at a deep transition, else None."""
        normal_node = k % schedule.m_normal == 0
        rho_deep = None
        if schedule.deep and normal_node:
            rho_deep = schedule.update_tiers(P, route, k, deep, fast, slow)
            self.kick_fine_transition(
                P, route, schedule.fine_transition_dts(k), deep, pf)
            self.kick_band(
                P, route, schedule.fast_dts(k), fast, pf, route.before)
            schedule.commit(deep)
            schedule.commit(fast)
        elif schedule.deep:
            self.kick_fine_tier(P, route, schedule.dt_deep[k], deep, pf)
            self.kick_band(
                P, route, (0.0, schedule.dt_deep[k], 0.0, 0.0), fast, pf)
        else:
            self.kick_fine(P, route, schedule.dt_deep[k], pf)

        if normal_node:
            dt = schedule.dt_normal[k // schedule.m_normal]
            if schedule.deep:
                self.kick_mid(P, route, dt, pf, slow, schedule.slow_dts(k))
                if k % schedule.m_root == 0:
                    schedule.commit(slow)
            else:
                self.kick_mid(P, route, dt, pf)
        return rho_deep

    def kick_fine(self, P, route, dt, pf):
        """The fine impulse: core FFT, q8 refund pairs, core-delta
        subcell pairs.  Zero when no patch is planned."""
        if route.plan.n == 0:
            return
        scale = P.kick_scale(pf)
        if route.selected.size:
            self.core.kick(route.cells, route.selected, P.vel, scale, dt)
        self.pairs.kick(
            route.cells, P.vel, scale, dt,
            covered=route.mask, subcells=route.subcells, level=1)

    def kick_mid(self, P, route, dt, pf, code=None, dts=None):
        """The middle impulse: band pairs and the patch FFT; ``code`` and
        ``dts`` give the band pairs per-target weights."""
        scale = P.kick_scale(pf)
        if route.plan.n:
            self.patch.kick(route.plan, route.cells, P.vel, scale, dt)
        pair_dt = dt if code is None else dts
        self.pairs.kick(
            route.cells, P.vel, scale, pair_dt, covered=route.mask,
            time_code=code)

    def kick_band(self, P, route, dts, code, pf, before=None):
        """Band pairs only, per-target weights (the fast tier: uncovered
        targets, which the patch gather never touches).

        ``before`` is the previous node's coverage when this node planned
        anew (else None).  The in-half (codes 1, 3) then cancels an
        impulse given under the old coverage, so it is routed by the old
        coverage and only the out-half (codes 2, 3) by the new: otherwise
        a pair that changed layer is kicked twice (2026-10-23: 15x
        total-momentum drift, all of it in this tier).  The band route
        reads only coverage, never the core selection."""
        scale = P.kick_scale(pf)
        if before is None:
            self.pairs.kick(
                route.cells, P.vel, scale, dts, covered=route.mask,
                time_code=code)
            return
        self.pairs.kick(
            route.cells, P.vel, scale, (0.0, dts[1], 0.0, dts[1]),
            covered=before, time_code=code)
        self.pairs.kick(
            route.cells, P.vel, scale, (0.0, 0.0, dts[2], dts[2]),
            covered=route.mask, time_code=code)

    def kick_fine_tier(self, P, route, dt, tier, pf):
        """Fine impulse to the persistent deep tier at an odd node."""
        if route.plan.n == 0:
            return
        scale = P.kick_scale(pf)
        dts = (0.0, dt, 0.0, 0.0)
        if route.selected.size:
            active = cp.zeros(route.cells.N ** 3, dtype=cp.uint8)
            active[route.cells.cid[tier != 0]] = 1
            self.core.kick(
                route.cells, route.selected, P.vel, scale, dts,
                time_code=tier, active=active)
            del active
        self.pairs.kick(
            route.cells, P.vel, scale, dts,
            covered=route.mask, subcells=route.subcells, level=1,
            time_code=tier)

    def kick_fine_transition(self, P, route, dts, code, pf):
        """Fine impulse at a cadence boundary with per-target weights."""
        if route.plan.n == 0:
            return
        scale = P.kick_scale(pf)
        if route.selected.size:
            self.core.kick(
                route.cells, route.selected, P.vel, scale, dts,
                time_code=code)
        self.pairs.kick(
            route.cells, P.vel, scale, dts,
            covered=route.mask, subcells=route.subcells, level=1,
            time_code=code)

    def free(self):
        """Drop the FFT workspaces; kernels and tables stay."""
        self.patch.free()
        self.core.free()
