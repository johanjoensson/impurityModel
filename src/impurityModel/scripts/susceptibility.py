"""The susceptibility run: ground state, susceptibilities on it, their file and the printed summary.

:func:`solve_and_save` is what ``impurityModel run`` calls for a ``[susceptibility]`` input.
"""

import os


def solve_and_save(model, meshes, basis, solver, *, comm, verbosity, cluster_label, n_matsubara, output, restart=None):
    """The two stages, then the file: ground state, susceptibilities on it, and (rank 0) ``output`` + summary.

    Collective on ``comm``. The ground state is the self-energy's (same builder, same options), solved and reported
    (``ground_state-<label>.{txt,json}`` next to ``output``) before any response function starts; each member
    is released once its response is done. ``output=None`` skips the file. ``restart`` (a
    :class:`~impurityModel.ed.restart.RestartFolder`) keeps the ground state in case the run is stopped.
    """
    # Looked up on the modules at call time, so a test can stand in for either stage.
    from impurityModel.ed import gs_problem, susceptibility

    ground_state = gs_problem.solve_valence_ground_state(
        model,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        report_dir=(os.path.dirname(output) if output else None) or None,
        log="derived",
        cap_label="",
        restart=restart,
    )
    result = susceptibility.susceptibility_from_ground_state(
        ground_state, meshes, verbosity=verbosity, n_matsubara=n_matsubara, release=True
    )
    del ground_state
    if (comm is None or comm.rank == 0) and result is not None:
        susceptibility.print_susceptibility_summary(result)
        if output is not None:
            susceptibility.save_susceptibility(result, output)
            print(f"\nSusceptibilities written to {output} (cluster '{cluster_label}').")
    return result
