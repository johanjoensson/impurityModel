# User guide

This guide is for running the package as a tool: installing it, feeding it a model, computing
spectra or a self-energy, and plotting the result. For how the code is organized internally see
[`architecture_overview.md`](architecture_overview.md); for the physics see
[`greens_function_theory.md`](greens_function_theory.md).

## Install

```bash
pip install numpy scipy cython "setuptools>=77.0.3" setuptools-scm
pip install --no-build-isolation -e .
```

`--no-build-isolation` requires the build prerequisites (first line) to already be present. The
C++/Cython layer needs Boost headers (set `BOOST_ROOT` for a non-standard location) and a
C++17 compiler (`CXX` / `CXXFLAGS` are respected). Editing anything under `src/cython/` requires
re-running the `pip install` to recompile.

Optional extras: `.[dev]` (pytest, pytest-mpi, black, ruff, mypy), `.[doc]`
(Sphinx). A threaded operator-apply is a compile-time option — install with
`IMPURITYMODEL_PARALLEL=1` (intended for few-rank-many-core nodes; do **not** combine it with
one MPI rank per core, which oversubscribes).

## The CLI

Everything is driven by one umbrella command with sub-commands:

```bash
impurityModel run             input.toml    [--check]   # any calculation, from one input file
impurityModel init            [--calculation ...]       # print a commented starter input file
impurityModel schema          [table]                   # the input-file key reference
impurityModel selfenergy      <h0>          [options]   # print the input file for a former command line
impurityModel susceptibility  <h0>          [options]   # likewise
impurityModel plot-spectra    spectra.h5    [options]   # plot from spectra.h5 (no re-solve)
impurityModel plot-rixs       spectra.h5    [options]
```

### Input files

`run` is the intended entry point. A calculation is described by a TOML file rather than a
line of flags, which buys three things the flags could not: parameters are named and grouped
rather than positional (`--ls 1 2 --nBaths 0 60 --nValBaths 0 10` was four order-coupled
lists), the file is validated before any solving happens, and it is archived into the output
so a result can be traced back to what produced it.

```bash
impurityModel init > input.toml                  # a starter file, every key documented
impurityModel run input.toml --check             # validate; no solver, no MPI
impurityModel run input.toml --show-resolved     # every value as the solver will see it
mpirun -n 8 impurityModel run input.toml
```

Worked examples for all three calculations live in the `examples/` directory of the repository;
the scripts in
`scripts/` are thin launchers over them. The full key reference is
[`input_format.md`](input_format.md), and `impurityModel schema <table>` prints any part of it
without leaving the terminal.

`impurityModel selfenergy` and `impurityModel susceptibility` used to start these calculations from a line of flags.
They now print the input file for such a line and calculate nothing (exit status 2, so that a job script notices).
Save what they print and start it with `run`; `--emit-toml` prints it without the message and with exit status 0.

`python -m impurityModel <subcommand> ...` is an equivalent entry point when the console script
is not on `PATH`. Every sub-command runs identically under MPI (`mpiexec -n N ...`). See
`impurityModel <subcommand> --help` for the full option set.

How much is printed:

| option | what is added |
|---|---|
| none | the results: ground-state energy, occupation and convergence, the size each Green's-function unit reached, warnings, the files written |
| `-v` | what each stage did: the occupation search, a compact ground-state summary (about 20 lines), the time of each stage and unit, all convergence checks |
| `-vv` | the full ground-state report, each symmetry class and each Green's-function unit |
| `-vvv` | every expansion cycle and Lanczos restart, and the memory of each phase |

The full report is also written to `ground_state-<label>.txt` / `.json`
beside the `.dat` outputs at every verbosity.

### When a run is stopped

If a job runs out of time, is cancelled or fails, start the same command again. It continues from the
folder `restart-<calculation>-<cluster>` beside the results, where a run keeps its finished parts:

| Calculation | Kept as soon as it is finished |
|---|---|
| `selfenergy` | the double counting, the ground state, and each Green's-function calculation |
| `susceptibility`, `spectroscopy` | the double counting and the ground state |

The folder is deleted when the run is complete. Delete it yourself to start from the beginning.

- Only the same calculation continues. If the Hamiltonian, an option or the program itself has changed, the run names
  the difference and computes everything again, so nothing passes from one DMFT iteration to the next.
- The number of nodes and MPI processes may change.
- A part that the memory limit cut short is computed again if the job now has at least 25% more free memory. With less
  it is used as it is, so that repeated restarts get further.
- `sigma_causality_tol` and `sigma_method` may be changed, and what is finished is still used. To skip a repair that
  takes too long, for example, stop the run, raise `sigma_causality_tol` and start it again.

Runs started from RSPt keep nothing yet: they are not continued.

## Inputs

1. **The non-interacting Hamiltonian `h0`** — a single-particle Hamiltonian. Two families of
   format exist, and they are not interchangeable:

   | Format | Indices | Read by |
   | --- | --- | --- |
   | `.h0` | flat, impurity block first, self-describing header | `spectroscopy`\*, `selfenergy`, `susceptibility` |
   | `.pickle` | labelled `(l,s,m)` / `(l,b)` operator dict | `spectroscopy`, `selfenergy`, `susceptibility` |
   | `.json` | crystal-field parameters | `spectroscopy`, `selfenergy`, `susceptibility` |
   | labelled `.dat` | labelled operator-term list | `spectroscopy`, `selfenergy`, `susceptibility` |

   `.h0` is what the RSPt interface's `build_h0` writes; it carries its own units, energy
   reference, orbital layout and basis, and is specified in
   [`h0_file_format.md`](h0_file_format.md). The labelled formats are read by
   `hamiltonian_io.py` and mapped to flat indices through `c2i`, which orders the orbitals
   differently — `hamiltonian_io.flat_h0_to_labelled` performs that relabelling for a `.h0`.
   A spectroscopy run builds spin–orbit coupling, the Coulomb interaction and the double counting in
   `(l,s,m)` labels; the file supplies the correlated valence shell and its bath, and the core
   shell — which has no bath of its own — is synthesized from the input file's parameters. In
   every format the impurity orbitals come first, then the bath orbitals.

   \* Only when the header guarantees `basis: "spherical"` and `spin_ordering: "down_first"`
   (which `build_h0` now always writes); see [Scope](h0_file_format.md#scope).

   Note the labelled `.dat` is an operator-term list (`(l,s,m) (l,s,m) re im`), **not** a
   dense matrix. `load_model` picks the reader by inspecting the file, not just its
   extension: a file with the `.h0` magic line is a `.h0` whatever it is called.

   A spectroscopy run combines
   it with the interaction (Slater–Condon `F_vv`/`F_cc`/`F_cv`/`G_cv`), spin–orbit coupling,
   a magnetic field, and the double-counting correction at runtime.
2. **The radial file** *(optional)* — the radial mesh and the radial part of the correlated
   orbitals, used by the NIXS excitation. Omit it and NIXS is skipped; every other spectrum is
   independent of it.

Instead of an `h0` file, a self-energy or susceptibility run can start from an `impurityModel_data.h5` archive, the
file the RSPt interface writes:

```toml
[hamiltonian.archive]
path = "impurityModel_data.h5"
# cluster = "Ni 1"      # default: the first
# iteration = 3         # default: the last

[many_body_basis]
truncation_threshold = 200000   # replaces what was recorded
```

The model, the temperature, the frequency meshes and all options come from the archive. What the file writes in
`[many_body_basis]`, `[solver]` and the frequency tables replaces the recorded value. A susceptibility run always takes
its frequencies from the file.

## Running a spectra calculation

Spectra are calculated from an input file: `impurityModel run input.toml` with
`calculation = "spectroscopy"`. `impurityModel init --calculation spectroscopy` prints a commented
starter file and `impurityModel schema spectroscopy` lists every key. The `[spectroscopy]` tables
choose the techniques and carry each one's mesh and broadening:

| Table | Meaning |
| --- | --- |
| `[spectroscopy]` | `w` (PES/XPS/XAS energy mesh), `w_loss`, `core_hole_broadening`, output file, cluster label. |
| `[spectroscopy.pes]`, `.xps`, `.xas` | `enabled` switch per technique. |
| `[spectroscopy.rixs]` | `enabled`, `w_in` (incoming-energy mesh), `final_state_broadening`, `adaptive_tol`. |
| `[spectroscopy.nixs]` | `enabled`, `radial_file`, `q`, `l_final`, `l_initial`, `broadening`. |

Every energy is in `[units].energy` (default eV); the temperature, Slater–Condon parameters,
spin–orbit coupling, double counting and the determinant cap (`truncation_threshold`, see
[How the determinant cap is decided](basis_and_restrictions.md#how-the-determinant-cap-is-decided))
have their own tables. A worked NiO L-edge run is `examples/NiO_10bath_spectra.toml`:

```bash
mpiexec -n 8 impurityModel run examples/NiO_10bath_spectra.toml
```

From Python the same run is

```python
from impurityModel.api import calc_spectroscopy, save_spectra, load_spectroscopy_requests

requests = load_spectroscopy_requests("impurityModel.toml")     # or build PESOptions, XASOptions, ... by hand
result = calc_spectroscopy(model, requests, basis, solver, comm=comm)   # dict on rank 0, None elsewhere
save_spectra(result, "spectra.h5")
```

and `calc_xas`, `calc_rixs`, `calc_pes`, `calc_xps`, `calc_nixs` calculate one spectrum alone.

The runtime `GF_*` tuning knobs (solver method, memory caps, sector cache, adaptive RIXS
sampling) are environment variables — see [`configuration.md`](configuration.md). For example,
persist the RIXS sector eigendecompositions across runs with `GF_SECTOR_CACHE_DIR=/scratch/...`.

## Outputs: `spectra.h5`

A run writes a single HDF5 file, `spectra.h5`, one group per spectrum:

| Dataset | Contents |
| --- | --- |
| `PS/spectra` | Photoemission, per operator. |
| `XPS/spectra` | X-ray photoemission, per operator. |
| `NIXS/spectra` | Non-resonant inelastic x-ray scattering, per momentum transfer. |
| `XAS/tensor` *or* `XAS/projected` | XAS as the Cartesian polarization **tensor** (default) or per-projector spectra (with a projector file). |
| `RIXS/tensor` *or* `RIXS/projected` | RIXS as the Kramers–Heisenberg **tensor** (default) or per-projector maps. |

The tensor form stores the polarization-independent quantity; contracting it with a concrete
polarization is a cheap post-processing step, so you can re-plot with any polarization without
re-running the solve. No quick-look `.dat`/`.bin` files are written.

## Plotting

Two sub-commands post-process `spectra.h5` (no solver re-run); the standalone `plot_spectra` /
`plot_RIXS` console scripts are equivalent:

```bash
impurityModel plot-spectra spectra.h5 --pol x y z          # PS/XPS/NIXS, and XAS by contracting the tensor
impurityModel plot-rixs    spectra.h5 --pol-in x --pol-out y   # the RIXS map from RIXS/tensor
```

`plot-spectra` contracts the stored XAS tensor with the requested polarizations (`--pol`,
`--xmcd`/`--xld` for dichroism, `--tensor-components`) and can overlay the RIXS fluorescence
yield. `plot-rixs` contracts `RIXS/tensor` with `--pol-in`/`--pol-out` pairs and supports
`--mcd`, `--fy` (fluorescence yield), and `--cuts`/`--emission` energy-loss line cuts. Both
export `.dat` on request. See `--help` on each for the full option set.

## Self-energy (DMFT workflows)

An input file with a `[selfenergy]` table computes the impurity self-energy for DMFT-style workflows. It shares the
ground-state and Green's-function machinery with the spectra. `[selfenergy.real_axis]` and `[selfenergy.matsubara]`
(fermionic) choose the frequencies; the run writes the frequency-dependent Σ and impurity G in RSPt `.dat` format, the
static Σ to a `.dat` file, and a per-cluster HDF5 archive, `selfenergy-<cluster>.h5`. Started from an archive (see
above) it reproduces a recorded DFT-embedded run.

The archive also says how large the calculation was, for you to read (no calculation starts from it). The attribute
`ground state` has, as JSON, the determinant cap and who set it and, for each charge sector, the number of determinants,
the energy they are estimated to leave out (`residual_pt2`) and what stopped the basis if that is more than `e_pt2_tol`.
The dataset `Green's function units` is a list with, for each part of the Green's functions that was computed by itself,
its orbitals, the side (addition or removal), the thermal states and their weight, how many determinants it started from
and ended with, whether the function converged on these, and the limit that kept it from taking in more, if there was
one.

```python
import h5py, json
with h5py.File("selfenergy-cluster.h5") as f:
    print(json.loads(f["cluster"].attrs["ground state"]))
    print(json.loads(f["cluster/Green's function units"][()]))
```

The self-energy is `G0^-1 - G^-1`. That can have a positive imaginary part, which no self-energy has, because
determinants are left out. If it is larger than `sigma_causality_tol` allows, the run computes the orbitals concerned
again with the improved estimator, whose self-energy is causal by construction, and says how much the result changed.
Take it as a sign that the rest is less accurate than it could be, too: [known issues](known_issues.md) says what to
change. `sigma_method = "improved"` in `[solver]` uses this estimator for all orbitals, for a few times the work.

A run whose results are not causal even then ends with an error: that is a numerical failure. What was computed is in
`selfenergy-<cluster>-acausal.h5`, with the same datasets and the message in `failed check`. The usual files are not
written, so such a result cannot be picked up by accident.

The double-counting is fixed by pinning either a spectral peak or the impurity
occupation (`dc_peak.py`, `dc_gap.py`, `dc_occupation.py`; the closed-form FLL/AMF/Σ(∞) schemes are in `dc_static.py`).

## Susceptibilities

An input file with a `[susceptibility]` table computes the dynamical impurity susceptibilities (spin / orbital / charge
/ transverse) on a real mesh and the bosonic Matsubara mesh, writing `chi.h5` and a Curie/Van-Vleck/screening-scale
summary (the Hund's-metal diagnostic). It can start from an archive, too.

## Mixed valence: the charge-sector ensemble

By default a calculation forms a thermal ensemble over the charge sectors (N particles in the
impurity-plus-bath system) that lie inside the thermal window; with one relevant sector this is just the
ground state of that sector. `[many_body_basis] mixed_valence` (`"on"` or `"off"`; `"auto"` is accepted and
means on; the archive token is `mv`) switches it; `"off"` keeps the ground-state sector alone. The ensemble is
over neighbouring sectors, weighted by `exp(-(E_s - E_0)/tau)` with `tau` from `[temperature]`.

Two different physical situations are easy to confuse:

- **(A) Valence fluctuation at fixed N.** The impurity charge fluctuates, but the total particle
  number of the cluster is fixed. This is already handled by the ordinary ground state; it needs
  no ensemble.
- **(B) Thermal sector mixing.** Several total-N sectors lie within a few `tau` of the lowest.
  Only here is the ensemble physical. `on` is meaningful when `tau` is comparable to the sector
  gap; at low `tau` the extra sectors have weight ~`exp(-gap/tau)` and are dropped.

Default: every driver (self-energy, double counting, susceptibilities, spectra, RIXS) uses `on`: the
ensemble is formed only when more than one sector is thermally relevant. `on` with one relevant sector
is bit-identical to `off`; write `mixed_valence = "off"` to pin the winning sector alone.

Admission and weights: sectors whose weight is below the energy cut derived from `tau` are simply not
admitted, so at low `tau` even `on` gives a one-member ensemble (no warning). Admission is by energy alone: a
sector whose thermal solve is cap-bound, uncertified or has a residual above `e_pt2_tol` is still a member. Its
truncation widens the interval of `<N_imp>` instead (the energies are upper bounds, so the weight of the sector is
only bounded below); the JSON carries `n_imp_interval` beside `error_bar`, and a warning is printed when the
interval is wider than 0.05 e. Raise `truncation_threshold` to narrow it. Only the memory limit refuses a
member: the ensemble is then cut at it (the members solved before are kept, a near neighbour left out is named
with the reason). A residual that is stale, or that does not cover the whole thermal manifold, only warns.
Under a double-counting search the record carries `ensemble_weight_interval` and `ensemble_flagged_points`.
A legacy integer `mixed_valence` (`mv N`) means on when non-zero.

Ordering: the dominant member is the one whose thermal solve realised the lowest energy. The merged
states are sorted by energy, so `es[0]` is the global ground state. The self-energy's `gs_energies` are
that union, the energies `rhos` belongs to; `gs_ensemble["state_sector"]` labels each state.

Cost: a member whose weight is below `config.ENSEMBLE_GF_MIN_MEMBER_WEIGHT` (1e-3) gets no Green's
function. The self-energy merges the others, renormalised, and prints a note at every verbosity. The
member still enters the ground-state report, `thermal_rho` and `rhos`. Under `auto`, the
fixed-occupation double counting searches n(mu) continuously (as under `on`) when its sector-first
bracket collapses between two formed ensembles, which is where the dominant member changes.

How each driver merges the members: linear quantities (G, chi(w), spectra, RIXS maps) are
computed per member, normalised, and summed with the sector weights on rank 0; nonlinear ones
(Curie = `<M^2> - |<M>|^2`) are formed after the sum. Blocked transitions (a member whose
valence shell is full or empty) contribute zero spectral weight, not an error. With more than
one member `spectra.h5` also carries `ensemble/weights`, `ensemble/e0` and `ensemble/total` (the member electron counts). The weights depend
on the energy zero of the h0 file: shifting every one-body energy by D moves a sector's energy by
N_s*D, so the zero acts as a chemical potential. For spectra inputs that are not Fermi-referenced
the weights are therefore arbitrary; use `on` only with a Fermi-referenced h0.

A diagnostic, `gf_diagnostics.kms_pole_check`, compares addition and removal pole residues with
the grand-canonical relation `A_rem(w) = exp(-w/tau) A_add(w)`; it warns and never raises.
Example input: `examples/NiO_susceptibility_mixed_valence.toml`.

## Model Hamiltonians

Besides atomic shells with Slater-Condon integrals, an input file can describe a *model*: a
single-orbital Anderson model, a two-orbital Hubbard model, or any interaction you write down.
`examples/semicircular_siam/` is a worked single-orbital example.

**The shell.** A model shell gives its orbital count instead of an angular momentum:

```toml
[[shell]]
n_orbitals = 1        # instead of l; the shell has 2 * n_orbitals spin-orbitals
role = "valence"
nominal_occupation = 1
```

It cannot drive a spectroscopy run (the transition operators need `l`) and takes no
`[interaction.slater]`.

**Spinless Hamiltonians.** A `.h0` file that holds spatial orbitals only is declared as such and
copied to both spins; it is never guessed from an odd impurity block:

```toml
[hamiltonian.file]
path = "semicircular_star.h0"
spin = "degenerate"   # layout after doubling: [imp down, imp up, bath down..., bath up...]
```

**The interaction.** Exactly one `[interaction.*]` table. All of them become the same
Coulomb tensor in the RSPt convention, `H_U = 1/2 sum u4[i,j,k,l] c+_i c+_j c_l c_k` with
`u4[i,j,k,l] = <ij|V|kl>`, on the spin-orbitals `s*n + p` (spin down first).

| table | for |
| --- | --- |
| `[interaction.kanamori]` | `U`, `J`, `U_prime`, `J_pair`, each settable. One orbital is `U n_up n_dn`. |
| `[interaction.density_density]` | `U_opposite_spin` / `U_same_spin` matrices. |
| `[interaction.terms]` | explicit `<pq|V|rs>` elements, `[p, q, r, s, value]`: `spatial` ones are expanded over spin, `spin_orbital` ones are literal. Symmetry images are filled in. |
| `[interaction.u4_file]` | a `.npy` tensor, spin-orbital or spatial. |
| `[interaction.slater]` | Slater-Condon `F^k` on an `l` shell. |

The notation is the physicists' one: in `<pq|V|rs>` electron 1 goes `p -> r` and electron 2
goes `q -> s`. So `[0, 1, 0, 1, U']` is the inter-orbital density repulsion, `[0, 1, 1, 0, J]` the
exchange, and `[0, 0, 1, 1, J_p]` pair hopping. The Hubbard U of a single orbital is
`spatial = [[0, 0, 0, 0, U]]`. On an `l >= 1` shell the orbitals of a spatial form must be named,
`orbital_basis = "real_cubic"` or `"as_hamiltonian"`: Kanamori and density-density are not
invariant under a complex rotation, so this is never defaulted.

**Double counting.** `fll` and `nominal` take the averaged U and J from the tensor. These are
orbital-basis independent, so a model shell needs no spherical rotation. For Kanamori they are
the orbital averages `(U + (n-1)U')/n` and so on, not the table's intra-orbital `U`. For one
orbital, `[double_counting.nominal]` at `nominal_occupation = 1` is `U/2`: the particle-hole
symmetric point.

**Symmetry sectors.** The Green's-function blocks are read off the one-body part and then
checked against the interaction. A term that couples orbitals the one-body part keeps apart
(density-assisted hopping, or a spin-dependent term) merges their blocks. A term that
distinguishes orbitals the one-body part calls equivalent (a different U per degenerate
orbital) stops their Green's functions being copied from one another.

## Python API

The CLIs are thin wrappers over a small API (`impurityModel.api`). Build an `ImpurityModel` plus
option groups and call the solver directly — this is how the RSPt interface embeds the solver
in memory, no files involved:

```python
from mpi4py import MPI
from impurityModel.api import ImpurityModel, Meshes, BasisOptions, SolverOptions, calc_selfenergy

model = ImpurityModel(h0=h0_operator, u4=u4_tensor, impurity_orbitals={0: list(range(10))},
                      rot_to_spherical=rot)
result = calc_selfenergy(
    model,
    Meshes(iw=1j * matsubara_nu, w=real_mesh, delta=0.1),
    BasisOptions(nominal_occ={0: 8}, tau=0.002),
    SolverOptions(),
    comm=MPI.COMM_WORLD,
)
```

`ImpurityModel.from_h0_file(...)` builds the model from a file, and
`ImpurityModel.from_hdf5(archive)` / `load_selfenergy_archive(archive)` rebuild it (and the
option groups) from an `impurityModel_data.h5` archive.

## Sanity check

A collapsed basis is silent — it produces a zero spectrum, not an error. After a run, confirm
the spectrum is nonzero (e.g. `max|XAS| > 0`) and the impurity occupation is what you expect
before trusting the result. See the "d10 collapse" discussion in
[`basis_and_restrictions.md`](basis_and_restrictions.md).
