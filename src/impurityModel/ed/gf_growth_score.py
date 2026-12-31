r"""The second-order growth score of the pruned Green's-function growth (``gf_pt2_tol``).

A frontier determinant ``f`` (discovered, not yet in ``P``) gets

.. math::

    s_f = \max_k \sum_{c} \frac{|\rho_{fc}(z_k)|^2}{|z_k - H_{ff}|\,\|G_P(z_k)\|},
    \qquad \rho = H X(z),\quad X = (z - H_{PP})^{-1} Q_1,

over a uniform mesh ``z_k`` along a line at a fixed distance from the real axis (:func:`pt2_mesh`):
the coherent second-order weight of ``f`` in the resolvent, normalised by the size of ``G`` at that frequency, so
the summed score of the rows left out is a budget on the relative error of ``G``. See
``doc/plans/pt2_growth_rule.md`` for the measurements.

``rho`` costs no extra application of ``H``: the :class:`~impurityModel.ed.gf_shift_recycling.ShiftedGalerkin`
recursion is linear in the Lanczos block, so stepping it with the matvec output ``w_j = H v_j`` (every K row, which
the discovered matrix returns anyway) accumulates ``H X`` directly. The scores read the accumulator as it stood
before the block being decided is folded (its coefficients are known only after the step): a row first reached at
block ``j`` scores zero and is scored a scored block later; a deferred row is never banned.

Rank-local except where stated: the verdicts that steer collectives (``due``, the mesh drop, the cut) are functions
of replicated state.
"""

import numpy as np
from mpi4py import MPI

from impurityModel.ed.gf_primitives import calc_G
from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin
from impurityModel.ed.manybody_basis import collective_mass_cutoff
from impurityModel.ed.node_memory import release_freed_heap
from impurityModel.ed.SparseScatter import pt2_scores

#: Points of the uniform scoring mesh, and the fewest that are left when the memory is short
#: (:meth:`GrowthScorer.thin`). On cubic SrMnO3 (3 baths) the largest error of the self-energy is 7.5e-4 with 31
#: points, 1.5e-3 with 16, 2.1e-3 with 8 and 3.9e-3 with 4.
PT2_MESH_POINTS = 31
PT2_FEWEST_POINTS = 4
#: Score the frontier on every this-many-th block (the accumulator is stepped on every block regardless). Scoring every
#: block keeps the relative error of ``G`` inside ``gf_pt2_tol`` on everything measured; every 4th block is about
#: twice as cheap in growth and reaches 1.6 times it on paramagnetic NiO.
PT2_SCORE_EVERY = 4
#: Most matvec outputs held back before the accumulator is stepped with them in one sweep (between two scored
#: decisions nothing reads it). Each is ``16 w`` bytes per K row, against the accumulator's ``16 n_z (p + w)``.
PT2_FOLD_BATCH = 8
#: Storage of the scoring accumulator. The scores rank rows against a tail cut and need no more than single precision:
#: stored in ``complex64`` the retained sets of the exact models (semi7, two_channel9, tau 1e-2 .. 1e-4, both
#: cadences) are those of ``complex128`` to within 9 rows of 14,243 and ``G`` is the same to three digits, at half the
#: accumulator's memory. (A test that checks the accumulator against dense algebra sets ``complex``.)
PT2_ACC_DTYPE = np.complex64
#: What a decision holds for every row beside the accumulator: the diagonal element (16 B), and the row's number, score
#: and energy, with copies of them while the cut is looked for.
_DECISION_BYTES_PER_ROW = 70
#: A mesh point whose share of the frontier's score mass is below this on each of the first
#: :data:`PT2_DROP_BLOCKS` scored blocks that carry mass is dropped from the accumulator (``0``: never drop).
PT2_DROP_SHARE = 1e-3
PT2_DROP_BLOCKS = 10
#: Growth ends once the frontier has been inactive for as many blocks as it took to reach its last activity, and for
#: at least this many (a test that wants the unstopped run sets it very large). Activity is an admission, or the
#: frontier's score mass setting a new record: ``rho`` builds up with the Krylov space, so a frontier whose mass is
#: still rising has rows on their way to the cut, however long it admits nothing (SMO: the first admission by the rule
#: comes after more than 16 blocks, and stopping before it left 3e-2 in ``G`` against 1e-4).
PT2_QUIET_BLOCKS = 16
#: An admission is activity for the quiet stop only when the frontier's score mass before the cut exceeded this many
#: ``tau``. The cut admits *something* whenever that mass is above ``tau``, and a frontier can sit there: on LMO Mn7
#: (``gf_pt2_tol 1e-6``, DMFT iteration 15) the mass hovered at 0.4-1.5 ``tau`` from block 20 on, every admission after
#: block 24 took 1-4 rows at at most 1.53 ``tau``, and in production that trickle (one row every ~14 blocks) kept the
#: stop from firing for 49,843 blocks (7,400 s; the same unit grew for 345 blocks in the iterations either side, and the
#: self-energy did not move). The rows below the bar are still admitted; they only no longer keep the growth alive, so
#: the stop leaves at most this many ``tau`` of mass out. (Identical traces with a ``complex128`` accumulator: not a
#: rounding floor.)
PT2_ACTIVE_MASS = 2.0


class SeedWindow:
    """A scoring mesh for a unit that is not asked for a stretch of the real axis: ``n_points`` along the line
    ``Im z = im``, over the spectrum that the seeds see.

    ``G`` is analytic between that line and infinity, so its error anywhere above it (the Matsubara points, for the line
    through the lowest of them) is at most the largest on the line. Scored at the Matsubara points themselves the growth
    stops far too soon: there a determinant's weight is small beside that of the poles near the Fermi level, whatever it
    does to the self-energy. The spectrum is guessed from the first step of the recurrence: a chain that went on as it
    begins, with ``alpha`` and ``beta``, would have the bands ``alpha -+ 2 beta``. The real parts in ``reals`` (where
    ``G`` will be evaluated) are always inside."""

    def __init__(self, im, reals=(), n_points=PT2_MESH_POINTS):
        self.im, self.reals, self.size = float(im), [float(x) for x in reals], int(n_points)

    def points(self, alpha, beta):
        centres = np.linalg.eigvalsh(0.5 * (alpha + alpha.conj().T))
        reach = 2.0 * np.linalg.norm(beta, 2) if beta.size else 0.0
        reals = [centres[0] - reach, centres[-1] + reach, *self.reals]
        return np.linspace(min(reals), max(reals), self.size) + 1j * self.im


def pt2_mesh(eval_meshes, delta, n_points=PT2_MESH_POINTS):
    """The scoring mesh in the frame of the recurrence's coefficients: an array, or a :class:`SeedWindow`.

    ``eval_meshes`` is :func:`~impurityModel.ed.gf_convergence._gf_eval_meshes`'s result: one array per requested
    axis, already in the coefficients' frame (``+e`` for every stacked thermal state). The real axis is the one whose
    points all share one nonzero imaginary part and sit at three or more distinct real parts (a Matsubara axis has
    ``Im z`` varying with the point). The mesh is uniform from the smallest to the largest real part over **all** the
    states' windows, at that imaginary part. Without one, it is the line through the evaluation points nearest to the
    real axis, or at ``delta`` from it when there are none, over the :class:`SeedWindow`.
    """
    meshes = [np.asarray(mesh, dtype=complex).reshape(-1) for mesh in eval_meshes or ()]
    for z in meshes:
        im = z.imag
        if z.size < 3 or np.ptp(im) > 1e-12 * max(1.0, float(np.abs(im).max())) or im[0] == 0.0:
            continue
        if len(np.unique(np.round(z.real, 12))) >= 3:
            return np.linspace(z.real.min(), z.real.max(), int(n_points)) + 1j * im[0]
    z = np.concatenate(meshes) if meshes else np.zeros(0, dtype=complex)
    z = z[z.imag != 0.0]
    im = z.imag[np.argmin(np.abs(z.imag))] if z.size else float(np.ravel(delta)[0])
    if im == 0.0:
        raise ValueError("the second-order growth rule needs a frequency off the real axis: no mesh and delta = 0")
    return SeedWindow(im, [z.real.min(), z.real.max()] if z.size else (), n_points)


class GrowthScorer:
    """The accumulator and the scores of one unit's growth pass. **Collective** where noted (``scores``).

    Parameters
    ----------
    zs : array or SeedWindow
        The scoring mesh (:func:`pt2_mesh`), in the recurrence's frame. A window has its points from the first fold on.
    tau : float
        The budget of the score mass left out by one admission (the option ``gf_pt2_tol``).
    comm : MPI.Comm or None
    every, drop, drop_blocks
        :data:`PT2_SCORE_EVERY`, :data:`PT2_DROP_SHARE`, :data:`PT2_DROP_BLOCKS`.
    """

    def __init__(self, zs, tau, comm, every=None, drop=None, drop_blocks=None):
        self._window = zs if isinstance(zs, SeedWindow) else None
        self.zs0 = np.zeros(zs.size, dtype=complex) if self._window else np.asarray(zs, dtype=complex).reshape(-1)
        self.tau = float(tau)
        self.comm = comm if comm is not None and comm.size > 1 else None
        # Read at construction, not at definition: a test (or a study) can set the module constants.
        self.every = max(1, int(PT2_SCORE_EVERY if every is None else every))
        self.drop = float(PT2_DROP_SHARE if drop is None else drop)
        self.drop_blocks = int(PT2_DROP_BLOCKS if drop_blocks is None else drop_blocks)
        self.acc = None
        self._stash = None
        self._queue = []
        self._alphas = []
        self._betas = []
        self._beta_prev = None
        #: Recurrence blocks folded into the accumulator (replicated).
        self.blocks = 0
        #: Decisions that scored the frontier, and the block of the last one that admitted a row (replicated).
        self.scored = 0
        self.last_admission = None
        #: The block of the last admission that counts as activity (:data:`PT2_ACTIVE_MASS`), and the frontier's
        #: global score mass before the latest cut (replicated).
        self.last_active = None
        self.frontier_mass = 0.0
        #: Largest per-point frontier score mass seen, and the block that set it (replicated: the mass is global).
        self.peak_mass = 0.0
        self.last_rise = None
        #: Mesh points still in the accumulator, as indices into the full mesh.
        self.kept = np.arange(self.zs0.size)
        self.dropped = False
        #: Whether the memory was too short for the whole mesh (:meth:`thin`).
        self.thinned = False
        #: Per kept point: whether it carried a share of the mass on a scored block (the mesh drop's mask).
        self._live = np.zeros(self.zs0.size, dtype=bool)
        self._seen = 0
        #: Rows the rule admitted after the first shell (replicated, running).
        self.admitted = 0
        #: Retained size at the start of the growth: a unit that has not grown past it has nothing to restart on, so
        #: its recurrence must run to its own convergence, never be cut by the quiet stop.
        self.n_start = None
        #: The next decision scores whatever the cadence says (:meth:`force_due`; replicated).
        self._forced = False

    def thin(self):
        """Keep every other mesh point, the ends among them (31, 16, 8, 4): half the accumulator's memory. The points
        that stay carry on as if nothing had happened. Returns whether there were any to give up: not below
        :data:`PT2_FEWEST_POINTS`. Replicated; the caller decides it collectively."""
        n = self.kept.size
        if n <= PT2_FEWEST_POINTS:
            return False
        stays = np.zeros(n, dtype=bool)
        stays[np.round(np.linspace(0, n - 1, max(PT2_FEWEST_POINTS, (n + 1) // 2))).astype(int)] = True
        self._keep(stays)
        self.thinned = True
        return True

    def _keep(self, stays):
        """Go on with the mesh points of the mask ``stays`` alone, and give back the memory of the others."""
        if self.acc is not None:
            self.acc.keep(stays)
            release_freed_heap()
        self.kept, self._live = self.kept[stays], self._live[stays]

    @property
    def zs(self):
        return self.zs0[self.kept]

    def stash(self, w_k):
        """The matvec output ``H v_j`` over every K row of the block about to be decided (kept by reference)."""
        self._stash = w_k

    def fold(self, alpha, beta):
        """Queue the stashed block with ``alpha`` and the previous ``beta`` of the step the recurrence just accepted;
        ``beta`` (the ``(k, p)`` factor of its TSQR) is kept for the next fold and for ``||G_P||``. The accumulator
        is stepped with the queue once the next decision scores (or after :data:`PT2_FOLD_BATCH` blocks): one sweep
        over it for the whole queue (:meth:`ShiftedGalerkin.step_many`), so it is current exactly when it is read."""
        w = self._stash
        self._stash = None
        if w is None:
            return
        if self.acc is None:
            if self._window:
                self.zs0 = self._window.points(alpha, beta)
            self.acc = ShiftedGalerkin(self.zs, w.shape[0], dtype=PT2_ACC_DTYPE)
        self._alphas.append(np.array(alpha, dtype=complex))
        self._queue.append((w, self._alphas[-1], self._beta_prev))
        self._betas.append(np.array(beta, dtype=complex))
        self._beta_prev = self._betas[-1]
        self.blocks += 1
        if self.blocks % self.every == 0 or len(self._queue) >= PT2_FOLD_BATCH:
            self.acc.step_many(self._queue)
            self._queue = []

    def due(self):
        """Whether the decision now scores the frontier (replicated): an accumulator exists and the block is on the
        cadence (or :meth:`force_due` asked for it). A decision that is not due admits nothing."""
        return self.acc is not None and (self._forced or self.blocks % self.every == 0)

    def force_due(self):
        """Make the next decision score off the cadence: the queued blocks are stepped into the accumulator first, so
        it is as current as on a cadence block. For a step whose residual broke down on a support that is still
        growing: the Krylov space closed on ``P``, not under ``H``, while rows waiting for the next scoring block may
        carry weight. Replicated; returns whether a decision can score at all (an accumulator exists)."""
        if self.acc is None:
            return False
        if self._queue:
            self.acc.step_many(self._queue)
            self._queue = []
        self._forced = True
        return True

    def gnorm(self):
        """``||G_P(z_k)||`` (Frobenius, ``(n_kept,)``): the seed block of ``(z - T)^-1`` from the recurrence so far."""
        n0 = self._alphas[0].shape[0]
        g = calc_G(self._alphas, self._betas, np.eye(n0, dtype=complex), self.acc.zs, 0.0, 0.0)
        return np.linalg.norm(g, axis=(1, 2))

    def scores(self, slots, diag):
        """``(s, mass)``: the score of each frontier row (``slots`` are K slots, ``diag`` their ``H_ff``) and the
        global score mass of the rows per kept mesh point (what the mesh drop reads). **Collective** (``mass``)."""
        acc = self.acc
        slots = np.ascontiguousarray(slots, dtype=np.int64)
        s = np.zeros(len(slots))
        mass = np.zeros(acc.n_z)
        # One compiled pass, row by row: no (n_z, rows) temporary (three of them were 744 B per frontier row at 31
        # points, three quarters of the accumulator's own row).
        diag = np.ascontiguousarray(diag, dtype=float)
        gn = self.gnorm()
        for offset, x in acc.solution_chunks():
            pt2_scores(x, offset, slots, diag, acc.zs, gn, s, mass)
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, mass, op=MPI.SUM)
        return s, mass

    def cutoff(self, s):
        """The score above which a row is admitted: one global tail cut of mass ``tau``. Also books the frontier's
        global mass before the cut (:attr:`frontier_mass`, what :meth:`note_decision` weighs). **Collective.**"""
        total = float(s.sum())
        self.frontier_mass = self.comm.allreduce(total, op=MPI.SUM) if self.comm is not None else total
        return collective_mass_cutoff(s, self.tau, self.comm)

    def note_mass(self, mass):
        """Book the frontier's global per-point mass of a scored decision (replicated, so every rank acts alike): the
        record the quiet stop reads (:data:`PT2_QUIET_BLOCKS`), then the mesh-point drop. After
        :data:`PT2_DROP_BLOCKS` scored blocks that carried mass, the points that held a share of it below
        :data:`PT2_DROP_SHARE` on every one of them are removed from the accumulator."""
        top = float(mass.max(initial=0.0))
        if top > self.peak_mass:
            self.peak_mass, self.last_rise = top, self.blocks
        total = float(mass.sum())
        if self.drop <= 0.0 or self.dropped or not total > 0.0:
            return
        self._seen += 1
        self._live |= mass / total >= self.drop
        if self._seen >= self.drop_blocks:
            self.dropped = True
            if not self._live.all():
                self._keep(self._live)

    def quiet(self, retained=None):
        """Whether the growth is over (replicated): the blocks since the last activity (an admission from a frontier
        above :data:`PT2_ACTIVE_MASS` ``tau``, or a record of the frontier's score mass; the start, when there was
        neither) are at least :data:`PT2_QUIET_BLOCKS` and at least the blocks that preceded it, i.e. the run is
        twice as old as its last activity."""
        if self.n_start is not None and retained is not None and retained <= self.n_start:
            return False
        last = max(self.last_active or 0, self.last_rise or 0)
        return self.blocks - last >= max(PT2_QUIET_BLOCKS, last)

    def bytes_for(self, n_rows, width):
        """What scoring takes for ``n_rows`` rows of this rank: the accumulator (before it exists, for a recurrence that
        starts with blocks of ``width`` columns) and, until a decision has shown it, what a decision needs beside it:
        its own arrays and the products that wait for it."""
        first = 0 if self.scored else n_rows * (_DECISION_BYTES_PER_ROW + 16 * width * (self.every - 1))
        return self._accumulator_bytes(n_rows, width) + first

    def _accumulator_bytes(self, n_rows, width=0):
        columns = 2 * width if self.acc is None else self.acc.columns
        return n_rows * self.kept.size * columns * np.dtype(PT2_ACC_DTYPE).itemsize

    @property
    def held_bytes(self):
        """What the accumulator holds on this rank: the rows in use."""
        return 0 if self.acc is None else self._accumulator_bytes(self.acc.n_rows)

    def release(self):
        """Drop the accumulator, the stash, the queue and the coefficient lists (GBs on a large unit); the counters
        the report reads stay."""
        self.acc = None
        self._stash = None
        self._queue = []
        self._alphas = []
        self._betas = []
        self._beta_prev = None

    def note_decision(self, n_admitted):
        """Book a scored decision (replicated counts; :attr:`frontier_mass` is the one :meth:`cutoff` booked)."""
        self.scored += 1
        self._forced = False
        if n_admitted > 0:
            self.last_admission = self.blocks
            self.admitted += int(n_admitted)
            if self.frontier_mass > PT2_ACTIVE_MASS * self.tau:
                self.last_active = self.blocks
