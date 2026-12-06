"""Root PM gravity: the BCC18 potential force, applied as a leapfrog kick.

Why two grids: a single TSC mesh aliases near Nyquist.  We deposit onto
two full ``(2N)^3`` grids, the second shifted by half a fine cell
(0.25 dx), and the solver treats the pair EXACTLY: the potential on each
grid couples both density spectra (``phi0 = S rho0 + C conj(w) rho1``,
see ``root_pm.potential``) instead of naively averaging them.

One evaluation: deposit both phases -> FFT each in place (after
``density_hat`` the rho buffer HOLDS its own spectrum) -> one multiply
turns the two density spectra into the two potential spectra, in place
-> two inverse FFTs -> one gather differences both potential grids with
the BCC18 stencil and kicks all three components ``v += dt * f`` -- the
PM force is never materialized, on the mesh or per particle.

Memory: the two ~4 GiB grids exist only inside a root kick (``free``
drops them after), and no other root grid exists.
"""


from ..gravity.root_pm import (
    PotentialSolver,
    allocate_grid,
    deposit_tsc,
    gather_kick_bcc18,
)


class PMGravity:
    """Two-phase interlaced BCC18 root-mesh force, applied as impulses."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.solver = PotentialSolver(cfg)
        self.rho = [None, None]

    def kick(self, P, dt, pf=1.0):
        spectra = []
        for phase in range(2):
            if self.rho[phase] is None:
                self.rho[phase] = allocate_grid(self.cfg)
            self.rho[phase].fill(0)
            deposit_tsc(P, self.rho[phase], phase)
            spectra.append(self.solver.density_hat(self.rho[phase]))

        phi0, phi1 = self.solver.potential(spectra[0], spectra[1], pf)
        gather_kick_bcc18(P, phi0, phi1, dt)

    def free(self):
        """Drop grids and FFT workspace, retaining kernel factors."""
        self.rho = [None, None]
        self.solver.free()
