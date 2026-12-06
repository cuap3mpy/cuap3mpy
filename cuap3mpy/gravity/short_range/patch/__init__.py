"""Adaptive patches (q = 8): fine-mesh residual force for dense regions.

Reading order = data flow:
    plan.py    cell list -> non-overlapping 4/8/16-cell patch cubes
               plus a coverage mask
    kernel.py  the two potential laws (child mesh, root block) and the
               fold symbols of each patch size, cached
    solver.py  the spectral solve: child S rho and parent S_1 (c rho),
               batched, one fused BCC18 gather of child minus parent;
               deposit/gather live in the shared ``..mesh``
"""

from .plan import build_plan
from .solver import PatchSolver
