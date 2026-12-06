"""GPU halo finding and measurement.

Reading order = data flow:
    fof.py      FoF(b = 0.2) via grid binning + lock-free union-find
                -> members grouped by halo
    catalog.py  HaloProperties: one spherical-property implementation
                HaloCatalog: in-core FoF followed by HaloProperties
    slab.py     SlabHaloCatalog: host-resident slab-union FoF + HaloProperties
"""

from .fof import find_fof
from .catalog import HaloCatalog, HaloProperties
from .slab import SlabHaloCatalog
