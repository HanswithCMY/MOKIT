# Gamma-point Berry localization

This fork adds an OpenMP kernel to `mokit.lib.gaussian.pbc_loc` and an
optional NumPy archive of orbital centers and spreads. Existing positional
arguments keep their meanings. The kernel operates on the orbitals selected
by the caller. It makes no assumptions about the elements in the cell.

## Build and check

Build the Python modules and utilities from this checkout using the
[source installation instructions](../README.md#installation). The new
Fortran source is part of the existing `lo` extension. Use the same Python
environment for f2py and PySCF.

For example, on Linux with gfortran, OpenMP and a system OpenBLAS, run
the following from the root of a clean checkout. For comparisons with the
original routine, compile both the Fortran objects and f2py sources with
consistent floating-point flags.

```sh
export MOKIT_ROOT="$PWD"
export PATH="$MOKIT_ROOT/bin:$PATH"
export PYTHONPATH="$MOKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
(
  cd src
  make -f Makefile.gnu_openblas all MKL_FLAGS="-lopenblas" \
    FFLAGS="-O3 -cpp -fPIC -fopenmp -ffp-contract=off" \
    F2_FLAGS='--f90flags="-O3 -cpp -fopenmp -ffp-contract=off" -I. -lgomp'
)
OMP_NUM_THREADS=1 python -m pytest -q test/unit/test_berry.py
OMP_NUM_THREADS=4 python -m pytest -q test/unit/test_berry.py
```

The FCH integration tests use PySCF and the `bas_fch2py`, `fch2inp` and
`bas_gms2py` utilities. They generate a water dimer in a temporary directory.
The kernel tests compare against `lo.berry`, including partial panels and
skipped rotations. Run pytest with `-rs` to see any missing dependencies.

## Localize all occupied orbitals

```python
import numpy as np
from mokit.lib.gaussian import pbc_loc

pbc_loc("frame.molden", box=np.diag([15., 15., 30.]),
        init_guess="input", mo_idx=None, proj_list=None,
        dis_tol=27., conv_tol=1.e-6, maxcyc=10000, DIIS=False,
        berry_backend="auto", wannier_xyz="centers.xyz",
        wannier_npz="moments.npz")
```

Replace the example box with the actual cell in Angstrom. A CP2K input
or include file containing the `&CELL` section, such as `box="structure.inc"`,
is also accepted. Pass `old_fch="frame.fch"` to reuse a converted
wavefunction. For a matched comparison, repeat in separate output paths
with the same input, initial guess, precision and thread count.

| `berry_backend` | Behavior |
|---|---|
| `"auto"` (default) | Use the dense kernel for at least ten selected orbitals, DIIS off and maximum periodic interatomic distance strictly below `dis_tol`. Otherwise use the original routine. |
| `"original"` | Call the existing `lo.berry` routine. |
| `"dense"` | Require the dense kernel. Raise an error if the conditions above do not hold. |

The log identifies the backend. These options apply to Berry localization.
The PM algorithm and the selection made by `mo_idx` or `proj_list` are
unchanged. In particular, selecting the dense kernel does not undo a
projection. To allow rotations between liquid and metal orbitals, retain
the full occupied space and assign centers afterwards.

The dense kernel traverses pairs in the original Jacobi order. It computes
angles in panels of 64 columns. Entries needed by later pivots are updated
immediately. Once a pivot row is finished, its remaining updates cannot
affect any angle in this sweep. The kernel replays those updates and the
orthogonal transformation in batches of 16 rows, preserving the order of
rotations on each entry. It multiplies the input coefficients by the final
transformation once.

When neither orbital in a pair has rotated during the previous sweep or so
far in this sweep, its two diagonal moments and cross moment are unchanged.
The pair already failed the single-rotation threshold in `lo_info`, so the
kernel skips that calculation. A sweep with fewer than 12 rotations per
orbital on average switches the next sweep to one panel per row. Very
sparse sweeps run serially to avoid OpenMP barriers. The usual `conv_tol`
applies to the total gain over a whole sweep. Floating-point rounding can
affect late rotations and the final local optimum.

If the dense solver exhausts `maxcyc`, `pbc_loc` raises before writing
centers or localized orbitals. Requesting `wannier_npz` also enables this
check on the original Berry path. Without that option the original path
retains its warning and file-output behavior.

## Periodic moments and site assignments

For an axis-aligned orthorhombic cell, `wannier_npz` saves the following
arrays. Rows follow the localized orbital order, excluding any atoms added
to the XYZ file by `ions_centers=True`.

| Array | Shape | Meaning |
|---|---|---|
| `lengths` | (3,) | Box lengths in Å |
| `centers` | (n, 3) | Wrapped centers in Å |
| `moment` | (n, 3) | Raw complex first periodic moments at the three reciprocal lattice vectors |
| `norms` | (n,) | Diagonal of the orbital overlap matrix |
| `variance` | (n, 3) | Second periodic cumulants in Å² |

The final moments use the full AO Fourier integrals, including both matrix
triangles. Along axis $j$, with $G_j=2\pi/L_j$, the variance is
$-2\log(|M_j|/\langle\psi|\psi\rangle)/G_j^2$. This determines the three
axis widths. It does not determine cross-axis covariances.

Choose the site coordinates and the expected number of centers from the
pseudopotentials and chemistry. For example, for sites with four doubly
occupied orbitals each, supply a three-column file of coordinates in Å.

```python
from mokit.lib.wannier import assign_wannier_centers

sites = np.loadtxt("sites.dat", ndmin=2)
with np.load("moments.npz") as data:
    ids, offsets, delta = assign_wannier_centers(
        data["centers"], sites, data["lengths"], cutoff=1., n_per_site=4)
    centroids = (sites + delta) % data["lengths"]
    widths = np.sqrt(2. * data["variance"][ids])
```

`ids` contains zero-based indices. `offsets` uses the minimum image relative
to each site, and `delta` is the equal-weight mean of those offsets.
Unassigned centers are allowed. The helper rejects shared centers or an
unexpected count at a site. The widths above use the convention
$\rho \propto \exp(-\sum_j (r_j-c_j)^2/a_j^2)$.
