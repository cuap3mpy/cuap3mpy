"""Matter power spectrum of a periodic particle set.

    k, P, nmodes = power_spectrum(pos, box, nmesh)

``pos`` is (3, n) float32 in [0, box) Mpc/h, host or device; ``k`` is in
h/Mpc and ``P`` in (Mpc/h)^3, averaged over the integer shells
|k| = i k_f (k_f = 2 pi / box) up to the mesh Nyquist frequency.  Mass
goes to the mesh by TSC on two grids offset by half a cell, whose average
cancels the leading alias (interlacing); the TSC window sinc^3 per axis
is divided out and the Poisson shot noise box^3 / n subtracted.  This is
the estimator of the paper's P(k) comparisons, without box folding.
"""

import cupy as cp
import cupyx
import numpy as np

chunk = 1 << 22          # particles assigned per pass


def mesh_tsc(grid, pos, spacing, shift):
    """Add the TSC mass of ``pos`` to the periodic cubic ``grid``, whose
    node j sits at (j + shift) * spacing."""
    nmesh = grid.shape[0]
    flat = grid.ravel()
    n = pos.shape[1]
    for p0 in range(0, n, chunk):
        p1 = min(p0 + chunk, n)
        centers = []
        weights = []
        for c in range(3):
            x = cp.asarray(pos[c][p0:p1], dtype=cp.float64)
            t = x / spacing - shift
            center = cp.rint(t)
            d = t - center
            centers.append(center.astype(cp.int64))
            weights.append((0.5 * (0.5 - d)**2, 0.75 - d * d,
                            0.5 * (0.5 + d)**2))
        for ox in range(3):
            ix = (centers[0] + ox - 1) % nmesh
            for oy in range(3):
                ixy = (ix * nmesh + (centers[1] + oy - 1) % nmesh) * nmesh
                wxy = weights[0][ox] * weights[1][oy]
                for oz in range(3):
                    index = ixy + (centers[2] + oz - 1) % nmesh
                    cupyx.scatter_add(flat, index, wxy * weights[2][oz])


def power_spectrum(pos, box, nmesh):
    """Shot-noise-subtracted P(k) of ``pos`` in integer k-shells."""
    n = pos.shape[1]
    f = cp.fft.fftfreq(nmesh)
    fx = f[:, None, None]
    fy = f[None, :, None]
    fz = cp.fft.rfftfreq(nmesh)[None, None, :]
    delta = None
    for phase in range(2):
        grid = cp.zeros((nmesh, nmesh, nmesh), dtype=cp.float64)
        mesh_tsc(grid, pos, box / nmesh, 0.5 * phase)
        grid /= grid.mean()
        grid -= 1.0
        modes = cp.fft.rfftn(grid) / float(nmesh)**3
        del grid
        if phase == 0:
            delta = modes
        else:
            # The shifted grid samples x + spacing/2: undo that phase.
            shift = cp.exp(-1j * cp.pi * (fx + fy + fz))
            delta = 0.5 * (delta + modes * shift)
        del modes
    window = (cp.sinc(fx) * cp.sinc(fy) * cp.sinc(fz))**3
    power = cp.abs(delta / window)**2 * box**3
    del delta, window

    kf = 2.0 * np.pi / box
    kmag = kf * nmesh * cp.sqrt(fx**2 + fy**2 + fz**2)
    # rfft stores half of k-space: every column but the first and last
    # stands for itself and its conjugate.
    weight = cp.full(power.shape, 2.0)
    weight[:, :, 0] = 1.0
    weight[:, :, -1] = 1.0
    shell = cp.rint(kmag / kf).astype(cp.int64).ravel()
    nbin = nmesh // 2 + 1
    nmodes = cp.bincount(shell, weights=weight.ravel(), minlength=nbin)[:nbin]
    ksum = cp.bincount(shell, weights=(kmag * weight).ravel(),
                       minlength=nbin)[:nbin]
    psum = cp.bincount(shell, weights=(power * weight).ravel(),
                       minlength=nbin)[:nbin]
    k = cp.asnumpy(ksum[1:] / nmodes[1:])
    P = cp.asnumpy(psum[1:] / nmodes[1:]) - box**3 / n
    return k, P, cp.asnumpy(nmodes[1:])
