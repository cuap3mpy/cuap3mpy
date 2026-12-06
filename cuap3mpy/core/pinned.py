"""Page-locked host arrays: the GPU's DMA engines read and write them
directly, so ``cp.asarray`` / ``.get(out=)`` run at PCIe speed (43 GB/s
up, 22 down measured on the RTX 5090, against under 10 GB/s pageable).

A bare ``cudaHostAlloc`` of the exact size -- cupy's pinned pool rounds
every block up to a power of two, which doubles a 25 GB store.  Page
locking is slow, so large buffers are made once and kept.
"""

import cupy as cp
import numpy as np


def pinned(shape, dtype):
    """Page-locked host array of the given shape and dtype (uninitialised)."""
    count = int(np.prod(shape))
    nbytes = count * np.dtype(dtype).itemsize
    mem = cp.cuda.PinnedMemoryPointer(cp.cuda.PinnedMemory(nbytes), 0)
    return np.frombuffer(mem, dtype, count).reshape(shape)
