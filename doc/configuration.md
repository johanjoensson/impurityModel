# Configuration reference

Every runtime-tunable parameter of the solver stack is an environment variable read through
the central registry in `impurityModel/ed/config.py`. Set them in the shell (or a run script)
before launching a calculation:

```bash
APPLY_ROW_CHUNKS=4 GF_SECTOR_CACHE_DIR=/scratch/sectors \
    mpiexec -n 16 impurityModel selfenergy ...
```

Knobs are read **lazily** on every access, so a variable set at any point takes effect on
the next read. A default of *derived* means the value is computed at the call site (from the
available per-rank memory or the communicator size) unless the variable overrides it.

> This table is generated from `config.dump()`; edit the `Knob` declarations in
> `impurityModel/ed/config.py`, not this file. Regenerate with
> `python -m impurityModel.ed.config > doc/configuration.md` (then re-add this header).

Output verbosity (`-v`/`-vv`/`-vvv` on `spectra`/`selfenergy`/`susceptibility`) is deliberately
**not** one of these knobs: it is a per-invocation CLI concern, not a run parameter that should
persist across a shell session the way a memory budget or a solver tolerance does. See
`impurityModel.ed.utils.Reporter` and the `--help` text of each sub-command.

## Memory

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `MEMORY_FRACTION` | float | `0.95` | How much of the memory that is free when a stage of the calculation starts it may fill, as a fraction. A stage is the ground state, the double-counting search or the Green's functions. The memory is divided evenly over the ranks on a node. With it an automatic `truncation_threshold` is chosen, and while a basis grows the memory in use is measured: the basis stops growing where the next step would go over. A `truncation_threshold` that you have set is kept, and only a warning says that the memory runs short. Lower the fraction if other programs on the machine will need more memory while the calculation runs. `0` switches the checks off: a basis then grows until the system ends the job. |

## Shifted linear solvers (BiCGSTAB with GMRES fallback; RIXS)

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `GF_GMRES_RESTART` | int | `40` | Krylov restart length of the GMRES fallback of the RIXS shifted solves (the solver for points BiCGSTAB leaves unconverged: its shadow-residual recurrence stagnates near a pole, GMRES minimizes the residual and has no such mode). Bounds the fallback's live Krylov blocks, so the memory model (memory_estimate) reads the same knob. |

## Green's-function work-unit decomposition

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `APPLY_ROW_CHUNKS` | int | `4` | How many row chunks a CIPSI selection round (`CIPSISolver._apply_block_and_redistribute`) splits its reference block into before applying `H` and redistributing. `1` applies the whole block at once. With `n` chunks one chunk's rows are applied, redistributed and accumulated in turn, so only one chunk's raw apply output, packed send buffer and receive buffer are alive at a time (measured on SrMnO3: the one-shot selection round holds 6x the owned candidate block, 243 MiB vs 673 at 4 chunks; `doc/plans/dc_smo_memory.md`, round 6). The result is exact up to floating-point summation order -- the same class of difference a change of MPI rank count makes. Ignored when the matvec has no redistribute to bound (serial). Costs `n` operator walks over the rows in total, not `n` times the work. |

## RIXS shift-recycling solver tiers

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `GF_SECTOR_DENSE_MAX` | int | *derived* | Largest sector the RIXS R1 spectral cache (SectorResolventCache) may densify and eigendecompose. The eigendecomposition holds ~3 dense (N, N) complex arrays (H, the eigenvector matrix, LAPACK workspace); unset, the cap is derived so that fits in a quarter of the memory that is free for each rank. 0 disables the tier. |
| `GF_SECTOR_CACHE_DIR` | str | `''` | Directory persisting SectorResolventCache eigendecompositions across runs. Empty = in-memory only. With it, the dominant one-time `eigh` cost (measured ~450 s at 5565 determinants; OpenBLAS's Hermitian eigensolvers are bound by their non-parallelizing reduction stage, and the measured alternatives are no faster with eigenvectors) is paid once per material instead of once per run. |
| `IMPMOD_MATVEC_PROF` | bool | `False` | Opt-in stage timer of the Green's-function recurrence (seconds, calls and the resident-set high-water per stage, printed to stderr every 30 s). A measurement aid: it has no collective inside and nothing reads its result back, so ranks may legitimately differ. |
| `GF_KRYLOV_RECYCLE_MAX_BYTES` | int | *derived* | Most bytes a rank may use for the vectors of one block-Lanczos run that serves all incoming energies of a RIXS map at once (KrylovShiftedResolvent). Unset, only the memory that is left bounds them. Where they do not fit, each energy is solved by itself, which is slower. `0` does that always. |

## RIXS incoming-energy sampling

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `GF_RIXS_WIN_CHUNK` | int | *derived* | Incoming-energy points per RIXS work unit. A unit is (eigenstate x contiguous wIn-chunk); contiguity preserves the warm-start locality of consecutive points, and a unit is atomic (the engine never reorders within one). Unset, the default targets ~3 units per rank so the packing has slack to balance without fragmenting the warm-start chains; a serial run gets one unit per eigenstate (maximal locality). |

## Ground state

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `IMPURITYMODEL_ROUTING_HASH` | str | `'nibble'` | Which hash decides determinant ownership (``routing_hash() % comm.size``): ``nibble`` (default) or ``orbital``. ``nibble`` weights each 4-orbital nibble by its popcount, so on an LMO-shaped basis it takes only ~1,500 distinct values and the busiest rank holds 2.6x the mean at 240 ranks (logged ``local[min,max]``); its communication graph is sparse at ground-state rank counts (57-80 peers of 240). ``orbital`` gives every orbital its own 64-bit weight: balanced to within 1.05x at every rank count tried (8-240), same cost per determinant, still an additive hash (a hop shifts it by a determinant-independent constant, which is what ``MatvecExchangePlan`` relies on), but a denser graph (every peer at 240 ranks, ~7.6 MiB/rank of MPI state on arrhenius). At GF colour widths (<= 40 ranks) the nibble graph is already complete. Read once per process by ``SlaterDeterminant::routing_hash`` (C++), so set it before Python starts; every rank must agree (:func:`assert_uniform`). Any other value aborts the process. |
| `GS_CERTIFY_MAX_SEED` | int | `1000` | Largest seed (determinants) a sector solve certifies. The certification plan is built from dense seed matrices on rank 0 (``n0^2`` complex, twice), and a search's plan store keeps each certified sector's class spans on every rank (up to ``n0^2`` complex per sector); a larger seed is solved by a single expansion, uncertified. |
| `GS_RANKING_CAP` | str | `'auto'` | Determinant cap under which the sector certifier first *ranks* its symmetry classes. Pass 1 stops a class once its basis reaches this size, or what memory allows if that is less (nothing is truncated), and bounds what it may still fall to; pass 2 continues only the classes that can still win, from their pass-1 determinants, under the full ``truncation_threshold``. On a cap-bound system (a metal) every class otherwise runs to the full cap before any is compared. ``auto`` (default): ``max(cap // 8, 20000)``, never above the cap; ``off`` ranks at the full cap (no pass-1 stop); an integer sets it. A class inside the ranking tail of the lowest, or tied with a contender within the error bars, is always continued, so a degenerate level keeps every member. |
| `GS_SECTOR_PRUNE` | bool | `True` | Stop the occupation walk's solve of a charge sector after the ranking pass when no symmetry class of it can come within the thermal window (``energy_cut(tau)``) of the lowest energy found so far: the lowest bound of its classes is above that line. Such a sector can neither win nor be a mixed-valence member; the walk table marks it ``pruned``. On UO2 this skips the full solves of N=1 and N=3 (127 and 76 mRy above, bounds within 20 mRy of their pass-1 energies). ``0`` solves every trial sector in full. |
| `GS_CERTIFY_WINDOW` | float | *derived* | Energy window, above the lowest seed class of a hard label, inside which the sector certifier expands a seed symmetry class (Hamiltonian units). Unset, it is `GS_CERTIFY_WINDOW_FACTOR` times the largest hybridization spread sqrt(<v|PHQHP|v>) of the classes' lowest seed states. |
| `GS_CERTIFY_WINDOW_FACTOR` | float | `3.0` | Multiple of the largest seed hybridization spread that sets the certifier's seed-class window when `GS_CERTIFY_WINDOW` is unset. Hybridization lowers a seed state by about sigma^2 / Delta, which reaches sigma as the charge-transfer gap Delta closes; three times the largest sigma covers every crossover that a single hybridization shell can drive, with margin. |
| `GS_MATVEC_EXCHANGE_BYTES` | int | `67108864` | Per-buffer byte bound on one round of the sparse graph matvec exchange. The send buffer holds one row block per destination neighbour and the receive buffer one `(local rows x columns)` block per source neighbour, so both scale with the graph *degree*; the exchange is chunked over the block's columns so that neither exceeds this bound (peak 2x, both are alive at once). This is a correctness guard, not a tuning: on a complete graph (every small rank count, or a Hamiltonian whose terms reach every rank) an unchunked send buffer would be the whole `(global rows - local rows) x width` product -- the several-GiB-per-rank buffer the row-chunked reduce-scatter was introduced to remove (`doc/plans/dc_smo_performance.md`). 64 MiB is at most +128 MiB per rank, 2.5% of the 5.2 GiB/rank the SrMnO3 double-counting job runs at; the production exchange (5 columns, 28 neighbours) is ~3 MiB and runs in one round, and the exchange is bandwidth-bound so extra rounds cost little down to a few MiB. Clamped at 1 GiB at the call site so `Neighbor_alltoallv`'s C-int element counts cannot overflow. |
| `MATVEC_DIRECT_READS` | bool | `True` | Compute the stored-matrix product on a fixed basis by reading the other ranks' vectors instead of sending partial sums. The stored `P H P` is Hermitian, so a rank gets its own rows from the columns it already stores once it can read the whole input vector, and the ranks of a node keep one copy of that together in `/dev/shm` (rows from other nodes are sent once per node). Measured on Dardel, two groups of 64 ranks on a node, four vectors: CrI3 455 to 73 ms per product, UO2 100 to 8.9 ms, SrMnO3 81 to 9.0 ms. It applies to the ground-state eigensolvers and to every Green's-function recurrence on a finished basis; while a basis grows the product is unchanged. The copy is bounded by `GS_MATVEC_EXCHANGE_BYTES` per rank of the node. Without shared memory, or when the stored matrix turns out not to be Hermitian, the product falls back to sending. `0` always sends: the results differ by rounding (another order of summation), and with a communicator over tens of nodes sending can be the cheaper one, because every node receives the whole vector. |
| `MATVEC_APPLY_PLAN` | bool | `True` | Work out what the operator does to many determinants at once: which rows it connects, with which sign and coefficient, and which rank owns each. Three things use such a plan. The columns of the stored matrix, of the ground state and of the Green's functions, are built from one, where otherwise the operator is applied to one determinant after the other. A round of the ground state's selection finds its candidates with one, in about half the memory. And while the basis of a Green's function grows, `H x` is computed from the plan instead of from the stored matrix: a product only adds up amplitudes, and sends each row of the result once, where the stored matrix sends partial sums for every row of the whole space. The matrix is not stored at all until the basis is final: the plan takes its place in memory. Measured on Dardel, groups of 64 ranks, four vectors: such a product 1450 to 243 ms for CrI3, 4145 to 218 ms for UO2, and 310 and 206 ms per growth step to make the plan. The operator's occupation restrictions hold. `0` applies the operator to one determinant after the other and computes the products from the stored matrix. So does an operator plans do not work for: an interaction beyond the first 64 orbitals, more than 256 orbitals in all, more than 65,535 different hopping amplitudes, or as many different occupations of the interacting orbitals on one rank. The results of the two differ by rounding (another order of summation). The buffers of a product are bounded by 8 MiB, or `GS_MATVEC_EXCHANGE_BYTES` if that is less. |
| `GS_NUM_WANTED` | int | *derived* | How many eigenstates the ground-state solve is expected to keep. It only helps to choose an automatic `truncation_threshold`, since the eigensolver needs memory for each of them; what is computed does not depend on it. Unset, the number found on the starting basis is taken. That can be too small: for SrMnO3 the solve kept 44 states with 20,000 determinants, 87 with 100,000 and about 105 with 950,000. If the cap then turns out too large for the memory, the basis stops growing before it reaches the cap, and the log says so. |

## Double-counting search

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `DC_GAP_LEVER_MIN` | float | `0.1` | Smallest response of the gap centre to the double-counting shift the `gap` criterion searches on: ``(delta_+ + delta_-) / 2``, the electrons the two gap edges move onto the impurity, measured at the guess from solves the search has already paid for. Below it, and with the guess not already converged, the criterion raises `DoubleCountingUnreachable` at once, with the measured edges, instead of searching: the centre is then a property of the bath, not of the impurity, and the shift it asks for is far outside what the solves at the guess say anything about. On the NiO 10-bath archive the lever is 0.02 (impurity-like edges give 0.5-1), and the search ran 22 evaluations without converging. `0` searches anyway. |
| `DC_DIAGNOSTICS` | bool | `False` | Everything about a double-counting calculation beyond its one-block result record. Every criterion emits that record unconditionally (:mod:`impurityModel.ed.dc_record`); this knob adds the two things too bulky to print every time. **Where the time went:** a search evaluates its observable dozens of times and each evaluation runs a whole ground-state occupation walk underneath, so the record's ``walltime`` says nothing about which of build / CIPSI expansion / diagonalization dominates, nor how many sector solves were redundant -- with this set the search runs inside a ``solver_trace.tracing()`` block and prints a per-trial-``mu`` table plus per-kind aggregates on rank 0. **What the dc matrix looks like:** the full ``dc_guess`` and ``dc`` matrices, which the record can only summarise by their per-orbital level, and which matter for a scheme whose ``dc`` is not a uniform shift (``sigma_inf``, or a ``dc_guess`` arriving from RSPt). Off by default: the accounting is free (one ``is None`` test per hook) but the report is several lines per ``mu`` and two complex matrices per call. |
