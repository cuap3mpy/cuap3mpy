"""The fixed smooth q32 mesh for the densest cells.

Reading order = data flow:
    fit.py     the 32-hat residual potential, fitted once for the fixed
               Gadget-spline split ``eps* = 0.07 dx`` against the exact
               parent read; the fluctuation filter 1 - w
    kernel.py  the residual law S and the parent's fluctuating law
               (1 - w) S8, cast per block size
    solver.py  deposit -> rFFT -> child potential S rho and parent
               potential (1 - w) S8 (c rho) -> one fused BCC18 gather of
               child minus parent.  Deposit and gather live in the
               shared ``..mesh``; the spectral solve is the patch's.

A selected pair gets C - G + A coeff from the meshes (C the patch child,
G the parent's fluctuating part, A coeff the residual) and the analytic
physical-minus-fixed softening from the routed pair kernel (mask value
2), so the mesh never depends on the physical law.  This is the only
level whose law is FITTED: the residual carries an irreducible
representation error (archived halo test, eps 0.05 dx: 0.15% RMS, 0.30%
max).
"""

from .solver import CoreSolver
