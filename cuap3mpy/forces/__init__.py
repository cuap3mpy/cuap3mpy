"""Force facades apply impulses directly to the particle velocities.

``PMGravity`` owns the root-mesh deposit, solve and gather.  The
short-range ``PatchPPGravity`` first builds one physical route, then its
fine and middle entries apply the local temporal tiers.  Each facade owns
and frees its transient grids; the integrator owns the cadence and dt.
"""

from .pm_gravity import PMGravity
from .patch_pp_gravity import PatchPPGravity
