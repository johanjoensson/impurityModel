"""The self-energy run: ground state, self-energy on it, and the files RSPt and the user read.

:func:`solve_and_save` is what ``impurityModel run`` calls for a ``[selfenergy]`` input. On rank 0 the results are
written to disk: the frequency-dependent self-energy and impurity Green's function in RSPt ``.dat`` format
(:func:`impurityModel.ed.greens_function.save_Greens_function`), the static self-energy to a ``.dat`` file, and
everything into a per-cluster HDF5 archive.
"""

import os

import numpy as np

from impurityModel.ed.archive import write_selfenergy_result


def _save_static(sigma_static, cluster_label, directory=None):
    """Write the static (Hartree-Fock) self-energy matrix to ``sigma_static-<cluster>.dat`` (real, imag)."""
    filename = os.path.join("." if directory is None else directory, f"sigma_static-{cluster_label}.dat")
    flat = np.asarray(sigma_static).reshape(-1)
    np.savetxt(
        filename,
        np.column_stack([np.real(flat), np.imag(flat)]),
        header=f"Static self-energy ({sigma_static.shape[0]}x{sigma_static.shape[1]}), row-major: Re Im",
    )
    print(f"Wrote static self-energy to {filename}")


def solve_and_save(
    model, meshes, basis, solver, *, comm, verbosity, cluster_label, output, report_dir=None, restart=None
):
    """The two stages, then the files: ground state, self-energy on it, and (rank 0) :func:`_save_results`.

    Collective on ``comm``. The ground state is solved and reported before any Green's function starts, so its
    report files exist even when the self-energy fails; each member is released once its self-energy is done.
    A self-energy that fails its causality check is saved apart, by the second stage, before that raises.
    ``report_dir`` is where the ground-state report and the ``.dat`` files go (``None``: the current directory).
    ``restart`` (a :class:`~impurityModel.ed.restart.RestartFolder`) keeps the finished parts in case the run is
    stopped, and supplies those an earlier, stopped run finished.
    """
    # Looked up on the modules at call time, so a test can stand in for either stage.
    from impurityModel.ed import gs_problem
    from impurityModel.ed import selfenergy as selfenergy_module

    ground_state = gs_problem.solve_valence_ground_state(
        model,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        report_dir=report_dir,
        restart=restart,
    )
    summary = ground_state.summary()
    result = selfenergy_module.selfenergy_from_ground_state(
        ground_state, meshes, solver, verbosity=verbosity, release=True, restart=restart
    )
    del ground_state
    if (comm is None or comm.rank == 0) and result is not None:
        _save_results(result, meshes, cluster_label, output, directory=report_dir, ground_state=summary)
    return result


def _save_results(result, meshes, cluster_label, output, directory=None, ground_state=None):
    """Rank-0 saving: RSPt ``.dat`` files for Sigma/G, static Sigma, and a per-cluster HDF5 archive.

    The ``.dat`` files go to ``directory`` (default: the current directory, where RSPt reads
    them); ``output`` is the archive's own path (:func:`~impurityModel.ed.archive.write_selfenergy_result`), and
    ``ground_state`` the :meth:`~impurityModel.ed.gs_stage.GroundStateResult.summary` it records.
    """
    from impurityModel.ed.greens_function import save_Greens_function

    if meshes.iw is not None and result["sigma"] is not None:
        save_Greens_function(result["sigma"], meshes.iw, "Sigma", cluster_label, directory=directory)
        save_Greens_function(result["gs_matsubara"], meshes.iw, "Gimp", cluster_label, directory=directory)
    if meshes.w is not None and result["sigma_real"] is not None:
        save_Greens_function(result["sigma_real"], meshes.w, "Sigma", cluster_label, directory=directory)
        save_Greens_function(result["gs_realaxis"], meshes.w, "Gimp", cluster_label, directory=directory)
    _save_static(result["sigma_static"], cluster_label, directory=directory)

    output = output or f"selfenergy-{cluster_label}.h5"
    write_selfenergy_result(output, cluster_label, result, meshes, ground_state=ground_state)
    print(f"Wrote self-energy archive to {output} (cluster '{cluster_label}').")
