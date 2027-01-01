# What the code-review fixes changed (December 2026)

The branch `feature/save-and-restart`, based on ded04611. This lists what a user or a maintainer will notice, and what
was measured. Timings are from a laptop (8 logical cores, 15 GB) unless it says otherwise.

## What you have to change

- **Reinstall** (`pip install --no-build-isolation -e .`): the compiled code has changed too.
- **`impurityModel selfenergy` and `impurityModel susceptibility` no longer calculate.** They print the equivalent input
  file for `impurityModel run` and end with exit status 2. Four converted cases gave identical results.
- **Options that are gone.** Set in the shell they are ignored without a message; in the `[environment]` table of an
  input file they are an error.
  - `GS_MAX_BLOCK_WIDTH` (set in the CrI3 job files), `GS_SELECTION_CHUNK`.
  - The memory options are one now: `MEMORY_FRACTION`, 0.95 of the memory that is free.
  - `gf_prune_tol`, `gf_first_shell_tol`, `sparse_green` (`dense_green` on RSPt's solver line). Old archives that hold
    them still read. `gf_pt2_tol = 0` means no pruning.
- **Printed output is different at every level.** Default: results, warnings, files written. `-v`: stages and unit times.
  `-vv`: the full report, every symmetry class and unit. `-vvv`: every cycle and the memory of every phase. Scripts that
  search the output need a look; for example "GF unit timing" needs `-v` now, and the cap lines say "memory limit" and
  "group(s) of ranks".
- **Scripts that import internals** need changes; `impurityModel.api` is the supported part. Occupation limits are an
  argument of every operator application (`OccupationWindow`) instead of `set_restrictions`; `Basis` takes 13 arguments;
  the response functions take one `ThermalStates`; the sizing probe is `python -m impurityModel.ed.cap_policy`.
- The RSPt interface's own tests pass unchanged. Its `CapLedger(ceiling=...)` has no effect any more.

## Errors, saving and restart

- An error on one rank ends the whole job. A rank that fails alone ends it within seconds.
- The Green's functions and the self-energy are saved before they are judged. An acausal result goes to
  `selfenergy-<label>-acausal.h5`.
- The ground state and every finished Green's-function unit are written as they finish, and the same calculation
  started again skips them. Parts that memory cut short are done again only if there is at least 25 % more memory. Not
  covered: spectra, RIXS and susceptibility units (the susceptibility's ground state is), and runs from RSPt.
- `run` can start from an archive, and the input file may replace the cap, other options and the meshes.

## Self-energy

- The check looks at the eigenvalues of the anti-Hermitian part, so violations between orbitals are seen. It may fail runs
  that pass today; none of the stored results (alpha-Ce, CoO, FCC Ni, FM-Gd, SrMnO3, LaMnO3, CrI3, NiO) does.
- A block that fails is calculated again with the symmetric improved estimator, which is causal however much was
  truncated. The plan had a finer `gf_pt2_tol` there; that does not help, because the accuracy of the ground state
  limits `G0^-1 - G^-1`. The shipped semicircular example fails the old formula and is repaired.
- `sigma_method = "improved"` uses it for all blocks, at 2.5 to 5.5 times the time for these blocks. Errors with default
  tolerances: a star model 1e-4 instead of 1.1e-2; the NiO d shell 0.011 instead of 0.15, where the self-energy is 85.
- It starts from about ten times as many determinants, and is slow when memory is short.
- Its orthogonalization is a QR that begins with the original operators, after the static part has been taken out.
  Löwdin's S^(-1/2) loses accuracy when the fluctuating part is small: error 6e-2 against 2e-9 at 3e-7 of the static one.

## Memory

- Ground state and Green's functions use all memory that is free (times 0.95), measured step by step. Caps, unit sizes and
  the reasons for stopping are in the output file.
- Larger automatic caps make runs longer where the cap binds. The ground state leaves room for the seeds of the largest
  Green's-function unit.
- There is no automatic cap for Green's functions. Units that memory stopped are not solved again on wider groups.
- The stored matrix takes about 6 bytes per element instead of 20 (8 with more than 65,536 different values).
- SrMnO3 (3 baths) in 1500 MiB on 2 ranks: 340,868 determinants, converged, everything done in 370 s at 88 % of the limit;
  two of its blocks stopped growing at the memory limit. An older build was killed there, with 230,116 determinants; I
  could not reproduce that kill or explain it.

## Ground state

- Whole ground-state stage before and after: NiO with 10 baths 64 to 22 s, SrMnO3 77 to 56 s, FCC Ni 163 to 136 s, NiO with
  5 baths 13 to 11.5 s.
- Handing 300,000 determinants with 10 vectors to the groups of ranks: 16.9 to 0.66 s, 40 % less memory.
- A cut by summed importance no longer separates equivalent determinants by rounding. One symmetry class of NiO (10 baths)
  used to end 0.1 Ry apart depending on the number of ranks. The ground state itself was the same.
- Still open: that class's state leaves the class and ends above the lowest one of its symmetry. Two other classes
  find the lowest one. A state that only such a class could find would be missed.
- Fixed: under a restriction that treats the two spins of an orbital differently the ground state could be missed.
- Eigenvectors stay orthogonal to rounding when a Lanczos block has a nearly dependent column (1e-7 before this fix, in a
  small model). The energies of the stored NiO and SrMnO3 problems did not change.
- Classes outside the thermal window are not converged for nothing. At a binding cap NiO's energies move by about 1e-6 Ry.
- The check for a truncated thermal ensemble and the retry the documents promised never worked and are gone: the
  ground-state solve certifies the window itself.
- Symmetry classes are still solved one after another on all ranks. Groups of ranks would save 4 to 16 % of the stage on
  4 to 8 ranks at most. The gain should grow with the ranks, which could not be measured: add up the `[pass 1]` lines of
  a cluster run at `-vv`, and build it if they are well over 20 % of the ground-state stage.

## Green's functions and RIXS

- One engine: states while the basis grows, the stored matrix on the final basis. All units grow by the second-order rule
  (`gf_pt2_tol`).
- A unit a little above 1,000 determinants could stop before it had converged (and said so). Errors were up to 80 % in
  small models at very narrow broadening and up to 7.7 % at weak points of CoO's RIXS tensor. Fixed.
- RIXS final states follow `gf_pt2_tol`. CoO, 4 ranks: the tensor is as fast as before and about 1,000 times more accurate
  (error 2e-7); the map with projectors is 40 % slower and 13 times more accurate. FeO could not be timed: old and new
  code both need more than 560 s for one incoming energy.
- Start vectors are no longer gathered on rank 0, and rank 0 decides the block width for all.
- A Green's function with NaN no longer counts as converged, and a NaN amplitude is no longer dropped silently.

## Double counting

- It no longer lowers the cap of the self-energy after it.
- Fixed: the peak and gap searches crashed when the criterion was undefined inside the interval, and the search went on
  without a value when a rank other than 0 ran out of memory.

## Code

- No function has more than 200 lines of code (19 did), 9 instead of 32 take 15 or more arguments, `memory_estimate.py` is
  three modules, and more than 2,000 lines of unused library code are gone.
- `gf_diagnostics.kms_pole_check` is kept but no report uses it.
- The stored NiO reference was wrong and is now an exact calculation. Several opt-in benchmarks were broken and run again.
- Five workloads (FCC Ni with 4 and 15 baths, NiO with 5 and 10, cubic SrMnO3 with 3) are now files in
  `src/impurityModel/test/workloads/`.
- The tests still use many private names. Only the tests of functions that were split have moved to public results.
