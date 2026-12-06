# cuap3mpy

GPU cosmological *N*-body simulation in Python, built on CuPy. `cuap3mpy` combines a scalar BCC18 particle-mesh telescope (interlaced root PM, adaptive $4\times$ patches, and dense $16\times$ cores) with directed radial short-range pair forces and transition-safe local r-RESPA time stepping.

One call evolves from cosmological parameters (internal 2LPT) or a MUSIC/Gadget HDF5 initial condition to $z = 0$ phase space, matter power spectra, and spherical-overdensity FoF halo catalogs.

---

## 1. System requirements

- **OS**: Linux x86-64 (tested on Ubuntu 22.04 LTS).
- **Software**: Python >= 3.9, `numpy`, `h5py`, and `cupy` matching the installed CUDA toolkit (tested with Python 3.12, NumPy 2.5, h5py 3.16, CuPy 14.2, CUDA 12.9).
  - Optional Boltzmann transfer tables (`transfer="camb"` or `"class"`) import `camb` or `classy` only once when building an uncached table; the default `"eh98"` needs neither.
- **Hardware**: One NVIDIA GPU (CUDA compute capability >= 6.0):
  - **>= 8 GB VRAM** for demos, validation, and runs up to $N = 384$;
  - **>= 20 GB VRAM** for GPU-resident $N = 512$ runs (tested on RTX 4090 24 GB and RTX 5090 32 GB; live peak ~16 GiB via CUDA's stream-ordered `MemoryAsyncPool`);
  - Larger runs (e.g. $N = 1008$, $1.02 \times 10^9$ particles) automatically stream eight octant tiles from pinned host RAM (`26 B/particle`, or `30 B/particle` with persistent IDs — ~27–31 GB host RAM at $1008^3$).

---

## 2. Installation

Install from PyPI (pure Python + runtime NVRTC kernel compilation; installs in a few seconds):

```bash
pip install cuap3mpy              # if CuPy is already installed
pip install "cuap3mpy[cuda12]"    # or install CuPy for CUDA 12 ("cuap3mpy[cuda11]" for CUDA 11)
```

Or install directly from GitHub / a local clone:

```bash
pip install git+https://github.com/cuap3mpy/cuap3mpy.git
# or from a local checkout:
pip install .
```

Force and transfer tables are generated automatically on first use (~30 s on an RTX 4090) and cached under `~/.cache/cuap3mpy` (override with the `CUAP3MPY_CACHE` environment variable).

---

## 3. Quick validation & demo

### Static force validation

```bash
python -m cuap3mpy.validate
```

Runs five gated tests against double-precision Ewald references (~50 s on RTX 4090 including first-time table generation, ~25 s cached):
- **A**: Radial pair-table holdout fit accuracy (`RMS < 1e-3`, measured `2.9e-4`)
- **B**: CUDA pair-kernel vs. host reference & two-body momentum antisymmetry (`< 2e-5` of $1/r^2$, `1` velocity quantum)
- **C**: Two-body routing sweep across root PM, band pairs, $q=8$ patches, and $q=32$ cores
- **D**: Patch telescope consistency (`RMS < 2e-5`, measured `1.0e-5`)
- **E**: BCC18 $6^3$ sub-cell phase-mean response (`mean RMS < 1e-3`, measured `3.0e-4`)

### End-to-end cosmological demo

```bash
python -m cuap3mpy.demo              # in-memory run; optionally pass snap.hdf5
```

Generates $128^3$ 2LPT initial conditions in a $100\ \text{Mpc}/h$ box (`Om0=0.3`, `sigma8=0.8`, `seed=42`), evolves from $z = 99$ to $z = 0$ (~14 s on RTX 4090), and prints $P(k)$ alongside linear theory and FoF halo counts (~5,475 halos).

---

## 4. Python API

### Minimal in-memory usage (scripts & Jupyter notebooks)

By default `sim.run()` writes no files to disk and releases internal solver GPU memory upon completion:

```python
import cuap3mpy as cap

sim = cap.Simulation(N=256, box=200.0, Om0=0.3, sigma8=0.8, seed=42)
sim.run()

pos = sim.P.pos                          # (3, n) float32 comoving positions [Mpc/h]
vel = sim.P.vel                          # (3, n) float32 peculiar velocities [km/s]
m200c = sim.halos.m200c[sim.halos.valid] # FoF halo M200c [Msun/h]
k, Pk, nmodes = sim.power_spectrum()     # k [h/Mpc], shot-noise-subtracted P(k) [(Mpc/h)^3]
```

### Multi-redshift snapshots, wCDM / Boltzmann transfers, MUSIC ICs & persistent IDs

```python
import cuap3mpy as cap

sim = cap.Simulation(
    N=512, box=350.0,                        # N^3 particles, box in Mpc/h
    Om0=0.3, OmL=0.7, Ob0=0.048, h=0.7,
    sigma8=0.8, ns=0.96, z_init=99.0, seed=42,
    transfer="eh98",                         # "eh98", "camb", or "class"
    w0=-1.0, wa=0.0,                         # CPL dark energy w(a) = w0 + wa(1 - a)
    ic="gaussian",                           # "gaussian", "fixed", "inverted", "fixed_inverted"
    zout=(3, 2, 1, 0.5),                     # intermediate snapshot redshifts
    ids=True,                                # track persistent particle IDs across steps
    softening=0.05,                          # nominal eps in root cells dx
    softening_law="gadget_spline",           # "gadget_spline" or "single_spline"
    streaming="auto",                        # "auto", False (GPU), or True (host-streamed)
)

# Or initialize directly from a MUSIC / Gadget HDF5 file:
# sim = cap.Simulation(music="IC.hdf5", zout=(2, 1), ids=True)

# Writes snap_z3.hdf5, snap_z2.hdf5, snap_z1.hdf5, snap_z0.5.hdf5, and z=0 snap.hdf5
# (pass halos=False to skip z=0 FoF halo finding):
sim.run("snap.hdf5")
sim.save_halos("halos.hdf5")
```

### Standalone analysis & I/O helpers

- `cap.power_spectrum(pos, box, nmesh)`: Interlaced dual-grid TSC power spectrum with window deconvolution and shot-noise subtraction on any `(3, n)` `Mpc/h` array.
- `cap.find_halos(pos, box, Om0=0.3, softening=0.05, streaming="auto")`: Exact periodic FoF ($b = 0.2$, $\ge 20$ particles) + spherical-overdensity properties (`M200c`, `R200c`, `Vmax`, shrinking-sphere `Center`, and `1, 2, 4, 8 eps` aperture masses).
- `cap.load_halos("halos.hdf5")`: Load a saved HDF5 or `.npz` halo catalog into a `Halos` object.
- `cap.load_snapshot("snap/")` & `cap.load_ids("snap/")`: Memory-mapped read of native fixed-point snapshot directories.

---

## 5. Command-line interface

After `pip install .`, run via `cuap3mpy` or `python -m cuap3mpy`:

```bash
# 2LPT cosmological run -> Gadget HDF5 snapshots + FoF halo catalog
cuap3mpy --N 512 --box 350 --transfer camb --zout 2,1,0.5 --ids \
    --out snap.hdf5 --halos halos.hdf5

# Run from a MUSIC HDF5 initial condition (skip halo finding with --no-halos)
cuap3mpy --music IC.hdf5 --out snap.hdf5 --halos halos.hdf5
```

Run `cuap3mpy --help` for the full list of options (`--w0`, `--wa`, `--ic`, `--softening`, `--softening-law`, `--streaming`, `--no-halos`, `--steps`).

---

## 6. Output file formats

Snapshot paths automatically select their format by suffix:

1. **Gadget/AREPO HDF5 (`.hdf5` or `.h5`)**
   - `Header`: `BoxSize` (`kpc/h`), `MassTable[1]` ($10^{10}\ M_\odot/h$), `Time` ($a$), `Redshift` ($z$), `Omega0`, `OmegaLambda`, `OmegaBaryon`, `HubbleParam`, `NumPart_Total`, `NumPart_Total_HighWord`, `Flag_DoublePrecision = 0`, `PersistentParticleIDs`.
   - `PartType1/Coordinates`: `(n, 3)` `float32`, comoving position in `[0, BoxSize)` `kpc/h`.
   - `PartType1/Velocities`: `(n, 3)` `float32`, Gadget velocity $u = v_{\text{pec}} / \sqrt{a}$ in `km/s`.
   - `PartType1/ParticleIDs`: `(n,)` `uint32` (`uint64` when $n \ge 2^{32}$). When `ids=True`, stores persistent Lagrangian lattice IDs `(ix * N + iy) * N + iz` (or input MUSIC `ParticleIDs`) across all redshifts.

2. **Native fixed-point directory (any path without `.hdf5`/`.h5`)**
   - Lossless phase-space dump: `header.json`, `qpos.npy` (`(3, n)` `uint32`, $x = (q + 0.5) L / 2^{32}$), `qvel.npy` (`(3, n)` `int32`, $a v_{\text{pec}} = q\,\text{dv}$), and optional `pid.npy`.

3. **FoF Halo Catalog (`.hdf5`/`.h5` or `.npz`)**
   - HDF5 layout: `/Header` metadata plus `/Halos/{Npart, M200c [Msun/h], R200c [Mpc/h], Vmax [km/s], Center (nh, 3) [Mpc/h], ApertureMass (nh, 4) [Msun/h], Valid}`.

---

## 7. Package layout

```text
cuap3mpy/
├── simulation.py     High-level Simulation API & standalone find_halos
├── __main__.py       Unified CLI entry point (cuap3mpy / python -m cuap3mpy)
├── resident.py       Single-GPU resident r-RESPA simulation driver
├── streaming/        Pinned-host octant-streamed driver (N = 1008+ path)
├── core/             Config, Cosmology, LinearPower (EH98/CAMB/CLASS), Particles, TimeSchedule
├── gravity/          BCC18 root PM, adaptive q=8 patches, q=32 cores, radial pair kernels
├── forces/           Root PM and short-range routing & local-tier kick orchestration
├── ic/               GPU de-aliased 2LPT, MUSIC/Gadget HDF5, Zeldovich, Abacus RVZel, test ICs
├── halos/            GPU lock-free FoF, slab-union FoF, shrinking-sphere & SO properties
├── power.py          Interlaced TSC matter power spectrum estimator
├── snapshot.py       Native fixed-point, Gadget HDF5, and halo catalog I/O
├── validate.py       Five-stage static force validation suite
└── demo.py           Self-contained 128^3 end-to-end cosmological demo
```

## License

BSD 3-Clause; see [LICENSE](LICENSE).
