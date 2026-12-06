"""The residual pair force: build-time fit and runtime kernel.

``reference`` defines the true force (periodic Ewald + softened
spline), ``fit`` subtracts the analytic root phase-mean response from it
and caches the band table, ``solver`` applies the finished table as a
directed cell-list traversal.
"""

from .fit import (
    load_table, pair_cutoff_dx, q8_cutoff_dx, q8_table,
    softening_delta_table)
from .solver import PairSolver
