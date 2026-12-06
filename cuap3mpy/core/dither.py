"""Stochastic rounding for the fixed-point velocity deposits.

Every kick writes ``q += floor(x + u)`` with ``u in [0, 1)`` hashed
from (lane, salt): the expected value is exactly ``x``, so impulses
smaller than half a quantum accumulate in expectation instead of dying
in the round-to-nearest dead zone.  Insurance for physics with
persistently tiny kicks (cold streams, weak-force regimes); on
L350N512 it measured identical to plain rint.

The lane is hashed from three words of the particle's own position
plus the component, ``lane(x, y, z, comp)`` -- the packed q where the
kernel holds it (drift, root gather), the float bits of the in-cell
fraction in the cell-list kernels (pairs, patch, core) -- and the salt
names the (step, stage); never a launch counter or an array index.  So
the draw a particle gets depends only on where it is and which kick
this is: the same whether the particles are kicked in one launch or
tile by tile, in batches or at once, which is what lets a streamed run
be compared bit for bit with the resident one.  It relies on tile-local
cell lists keeping the fraction bit for bit: positions are re-indexed
by cell, never rescaled.

``source`` is the CUDA device functions, prepended to each kick
module's kernel string; the driver sets ``dither.step`` at every node
and each stage draws ``stage_salt(STAGE)``.
"""

import numpy as np

source = r'''
__device__ inline unsigned int lane(
    unsigned int qx, unsigned int qy, unsigned int qz, unsigned int comp)
{
    return (qx * 73856093u ^ qy * 19349663u ^ qz * 83492791u) + comp;
}

__device__ inline double dither(unsigned int i, unsigned int salt)
{
    unsigned int x = i * 2654435761u ^ salt * 2246822519u;
    x ^= x >> 16; x *= 2654435761u;
    x ^= x >> 13; x *= 3266489917u;
    x ^= x >> 16;
    return (double)x * (1.0 / 4294967296.0);
}
'''

# Stages of one node.
DRIFT = 0
PAIRS = 1
PATCH = 2
CORE = 3
PM = 4
PAIRS_FINE = 5    # the q8/core-delta pair launch; band keeps PAIRS

step = 0          # the driver sets dither.step at every node


def stage_salt(stage):
    """The salt of one kick stage at the current step."""
    return np.uint32(8 * step + stage)
