"""Periodic root gravity on two interlaced fine TSC lattices.

Both drivers use the BCC18 scalar potential: ``potential`` builds its
joint factors, ``PotentialSolver`` applies them, and
``mesh.gather_kick_bcc18`` differences the two potential grids at the
particles.  The patch, core and streaming tile stages sample this same
operator, so every term belongs to one telescope.  ``mesh`` moves
particles to and from the two ``(2N)^3`` lattices.
"""

from .mesh import allocate_grid, deposit_tsc, gather_kick_bcc18
from .solver import PotentialSolver, potential_impulse, root_impulse
