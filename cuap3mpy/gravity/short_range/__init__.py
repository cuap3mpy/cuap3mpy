"""Short-range gravity, outside in: the shared cell list and patch
mesh (TSC deposit/gather-kick), then the three stages — ``pairs``
(residual pair band inside 1.5 dx), ``patch`` (adaptive q = 8 local
FFTs over dense regions), ``core`` (the softened force for the densest
cells, q = 32, on a fitted kernel)."""
