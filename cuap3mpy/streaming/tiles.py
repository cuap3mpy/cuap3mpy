"""Octant tiles: corners, ownership, ghost copies, migration.

The box of ``N`` fine cells splits into 2^3 octants of ``N/2``; tile t
= tx + 2 ty + 4 tz works on its octant plus ``pad`` fine cells of ghost
zone per side: the sub-box of ``n = N/2 + 2 pad`` cells whose corner
is ``(t bit) N/2 - pad``, wrapped -- the global mesh counted from that
corner.  The tile's local-periodic box is ``n dx`` wide; the tile PM
solves on it.

Owner: the octant holding the particle's cell (exactly one tile).
Ghost: every other tile whose sub-box holds the cell.  Both are integer
tests on the root cell; nothing is transformed.  Host storage is
tile-major -- tile t owns the slice ``bounds[t]:bounds[t+1]``.
``classify`` reads a slice on the GPU (owner tile per particle, ghost
bits per particle); ``ghost_copies`` extracts the plain host positions of
a slice's ghosts per target tile; ``migrate`` restores tile-major order
by moving only the migrants and concatenates the ghost copies per tile.
``decompose`` runs these three operations over a streamed pass of the
host store; the driver instead classifies each tile's slice right after
its drift, while it is on the GPU.

Ghost-zone safety: pad = 4 fine cells = 2 root cells covers the pair
cutoff (1.5) plus the patch pad (2).  A source wrapped in through a
tile face sits >= 4 cells from every owned particle, past the
residual's support, so it is dead.
"""

import cupy as cp
import numpy as np

from ..core.particles import device_source, launch

pad = 4             # ghost zone, fine cells per side
batch = 1 << 24     # particles per decomposition upload


class Tiles:
    """The 2^3 octant decomposition of an N-cell box."""

    def __init__(self, cfg):
        self.N = cfg.N
        self.half = cfg.N // 2
        self.n = self.half + 2 * pad

    def corner(self, t):
        """Corner cell of tile t's sub-box, wrapped."""
        N = self.N
        return (((t % 2) * self.half - pad) % N,
                ((t // 2 % 2) * self.half - pad) % N,
                ((t // 4) * self.half - pad) % N)

    slab = 1 << 27      # particle owners per upload in ``migrate``

    def classify(self, pos):
        """Per particle of the device positions: ``owner``, the owning
        tile (uint8), and ``ghostbits`` (uint8, bit t set when tile
        t's sub-box holds the particle but does not own it)."""
        n = pos[0].size
        owner = cp.empty(n, dtype=cp.uint8)
        ghostbits = cp.empty(n, dtype=cp.uint8)
        launch(owner_kernel, n, (
            pos[0], pos[1], pos[2], owner, ghostbits,
            np.int32(self.N), np.int32(self.half), np.int32(self.n),
            np.int32(pad), np.int32(n)))
        return owner, ghostbits

    def ghost_copies(self, pos, ghostbits):
        """Host position tuples of this slice's ghosts, per target tile."""
        out = []
        for t in range(8):
            i = cp.flatnonzero(ghostbits & cp.uint8(1 << t))
            if i.size:
                out.append(tuple(cp.asnumpy(q[i]) for q in pos))
            else:
                out.append(None)
        return out

    def decompose(self, host):
        """Domain decomposition, one streamed pass over the host store.
        Returns ``bounds`` (9,) and ``ghosts`` (8 host position tuples)."""
        batches = []
        for lo in range(0, host.n, batch):
            hi = min(lo + batch, host.n)
            pos = host.upload_positions(lo, hi)
            owner, ghostbits = self.classify(pos)
            owner.get(out=host.owner[lo:hi])
            batches.append(self.ghost_copies(pos, ghostbits))
        return self.migrate(host, batches)

    def migrate(self, host, batches):
        """After a pass has classified every particle (``host.owner``):
        move the migrants into their owner slices and concatenate each
        tile's ghost copies.  Returns ``bounds`` (9,) and ``ghosts``
        (host position tuples).

        The migrant slots of slice t are exactly filled by the records
        tile t owns elsewhere, so (src, dst) is one permutation of the
        misplaced records.  ``owner`` is counted and searched on the GPU
        one slab at a time; only the permutation (a few per cent of
        the particles) is handled on the host.
        """
        n = host.n
        counts = np.zeros(8, dtype=np.int64)
        for lo in range(0, n, self.slab):
            owner = cp.asarray(host.owner[lo:min(lo + self.slab, n)])
            counts += cp.asnumpy(cp.bincount(owner, minlength=8))
        bounds = np.zeros(9, dtype=np.int64)
        bounds[1:] = np.cumsum(counts)
        migrants = []
        for t in range(8):
            lo = int(bounds[t])
            hi = int(bounds[t + 1])
            owner = cp.asarray(host.owner[lo:hi])
            migrants.append(cp.asnumpy(cp.flatnonzero(owner != t)) + lo)
        del owner
        dst = np.concatenate(migrants)
        owner = host.owner[dst]
        src = []
        for t in range(8):
            src.append(dst[owner == t])
        host.move(np.concatenate(src), dst)

        ghosts = []
        for t in range(8):
            copies = [b[t] for b in batches if b[t] is not None]
            if copies:
                ghosts.append(tuple(
                    np.concatenate([part[comp] for part in copies])
                    for comp in range(3)))
            else:
                ghosts.append(tuple(
                    np.empty(0, dtype=np.uint32) for comp in range(3)))
        return bounds, ghosts


CUDA = device_source + r"""
extern "C" __global__ void owner(
    const unsigned int* qx, const unsigned int* qy, const unsigned int* qz,
    unsigned char* home, unsigned char* ghost,
    int N, int half, int n, int pad, int npart)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;
    int c[3] = {(int)root_cell(qx[p], N), (int)root_cell(qy[p], N),
                (int)root_cell(qz[p], N)};
    int h = 0;
    bool in[3][2];
    for (int axis = 0; axis < 3; axis++) {
        h |= (c[axis] >= half) << axis;
        for (int bit = 0; bit < 2; bit++) {
            int corner = bit * half - pad;
            in[axis][bit] = (c[axis] - corner + N) % N < n;
        }
    }
    unsigned char bits = 0;
    for (int t = 0; t < 8; t++)
        if (in[0][t & 1] && in[1][(t >> 1) & 1] && in[2][t >> 2])
            bits |= 1 << t;
    home[p] = (unsigned char)h;
    ghost[p] = bits & ~(unsigned char)(1 << h);
}
"""

module = cp.RawModule(code=CUDA)
owner_kernel = module.get_function("owner")
