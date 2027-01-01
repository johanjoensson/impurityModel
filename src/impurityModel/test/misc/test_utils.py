"""Unit tests for the pure formatting/utility helpers in ``impurityModel.ed.utils``.

These functions have no numerical algorithm behind them, so the tests pin down exact
formatted strings on small fixed inputs plus the column-alignment invariants the
pretty-printers promise.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.utils import (
    REPORT_WIDTH,
    V_DEBUG,
    V_DETAIL,
    V_RESULT,
    V_SUMMARY,
    Reporter,
    _float_field_width,
    matrix_print,
    matrix_to_string,
    partition,
    print_density_matrix_summary,
    report_banner,
    report_rule,
    vector_to_string,
)


# --------------------------------------------------------------------------- #
# _float_field_width
# --------------------------------------------------------------------------- #
def test_field_width_positive_single_digit():
    # "1.50" -> int_digits(1) + point(1) + n_prec(2), no sign column.
    assert _float_field_width(np.array([1.5]), n_prec=2) == 4


def test_field_width_reserves_sign_column_for_negatives():
    # A negative entry adds one leading sign column: "-1.50".
    assert _float_field_width(np.array([-1.5]), n_prec=2) == 5


def test_field_width_force_sign_adds_column_even_when_positive():
    assert _float_field_width(np.array([1.5]), n_prec=2, force_sign=True) == 5


def test_field_width_counts_integer_digits_of_largest_magnitude():
    # max_abs = 123.0 -> 3 integer digits, + point + 1 decimal = 5.
    assert _float_field_width(np.array([1.0, 123.0]), n_prec=1) == 5


def test_field_width_empty_defaults_to_single_integer_digit():
    assert _float_field_width(np.array([]), n_prec=3) == 1 + 1 + 3


# --------------------------------------------------------------------------- #
# vector_to_string
# --------------------------------------------------------------------------- #
def test_vector_to_string_real_exact():
    v = np.array([1.0, 2.0])
    # width 4 => "1.00", "2.00" joined by a single space.
    assert vector_to_string(v, n_prec=2) == "1.00 2.00"


def test_vector_to_string_auto_detects_real_when_imag_negligible():
    v = np.array([1.0 + 0j, 2.0 + 0j])
    assert vector_to_string(v, n_prec=2) == "1.00 2.00"


def test_vector_to_string_complex_uses_signed_imag_and_j_suffix():
    v = np.array([1.0 + 2.0j])
    out = vector_to_string(v, n_prec=1)
    assert out.endswith("j")
    assert "+2.0j" in out
    assert "1.0" in out


def test_vector_to_string_rejects_non_1d():
    with pytest.raises(AssertionError):
        vector_to_string(np.zeros((2, 2)))


# --------------------------------------------------------------------------- #
# matrix_to_string
# --------------------------------------------------------------------------- #
def test_matrix_to_string_one_line_per_row_and_aligned():
    m = np.array([[1.0, -20.0], [300.0, 4.0]])
    s = matrix_to_string(m, n_prec=1)
    lines = s.split("\n")
    assert len(lines) == 2
    # Every line has identical length => columns line up.
    assert len({len(line) for line in lines}) == 1


def test_matrix_to_string_offset_indents_every_row():
    m = np.eye(2)
    s = matrix_to_string(m, n_prec=1, offset=3)
    assert all(line.startswith("   ") for line in s.split("\n"))


# --------------------------------------------------------------------------- #
# matrix_print (stdout side effects)
# --------------------------------------------------------------------------- #
def test_matrix_print_vector_branch(capsys):
    matrix_print(np.array([1.0, 2.0]), n_prec=1)
    assert capsys.readouterr().out.strip() == "1.0 2.0"


def test_matrix_print_label_is_printed(capsys):
    matrix_print(np.eye(2), label="M", n_prec=1)
    out = capsys.readouterr().out
    assert out.startswith("M\n")


# --------------------------------------------------------------------------- #
# partition
# --------------------------------------------------------------------------- #
def test_partition_default_truthiness():
    passed, failed = partition([0, 1, 2, 0, 3])
    assert passed == [1, 2, 3]
    assert failed == [0, 0]


def test_partition_custom_predicate():
    passed, failed = partition(range(6), predicate=lambda x: x % 2 == 0)
    assert passed == [0, 2, 4]
    assert failed == [1, 3, 5]


def test_partition_empty():
    assert partition([]) == ([], [])


def test_partition_all_pass_and_all_fail():
    assert partition([1, 2], predicate=lambda _: True) == ([1, 2], [])
    assert partition([1, 2], predicate=lambda _: False) == ([], [1, 2])


# --------------------------------------------------------------------------- #
# report banners / rules
# --------------------------------------------------------------------------- #
def test_report_banner_full_width_and_title(capsys):
    report_banner("Ground-state report")
    lines = capsys.readouterr().out.splitlines()
    # Leading blank line, rule, indented title, rule.
    assert lines[0] == ""
    assert lines[1] == "=" * REPORT_WIDTH
    assert lines[2] == "  Ground-state report"
    assert lines[3] == "=" * REPORT_WIDTH


def test_report_rule_dashes_pad_to_width(capsys):
    report_rule("Screening")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ""
    assert lines[1].startswith("-- Screening ")
    assert len(lines[1]) == REPORT_WIDTH
    assert set(lines[1][len("-- Screening ") :]) == {"-"}


# --------------------------------------------------------------------------- #
# print_density_matrix_summary
# --------------------------------------------------------------------------- #
def test_density_matrix_summary_lists_only_large_offdiagonals(capsys):
    m = np.eye(10, dtype=complex)
    m[3, 7] = m[7, 3] = 0.02
    m[1, 2] = m[2, 1] = 1e-6  # below the tolerance -> not listed
    print_density_matrix_summary(m, "Bath density matrix (summary):")
    out = capsys.readouterr().out
    assert "Bath density matrix (summary):" in out
    assert "diagonal occupations:" in out
    # 10 diagonal entries wrap into two rows of 8 + 2 with index ranges.
    assert "[  0-  7]" in out
    assert "[  8-  9]" in out
    assert "(  3,  7) =  0.02000" in out
    assert "(  1,  2)" not in out
    assert "1 of 45" in out


def test_density_matrix_summary_prints_complex_offdiagonal(capsys):
    m = np.eye(3, dtype=complex)
    m[0, 2] = 0.01 + 0.02j
    m[2, 0] = np.conj(m[0, 2])
    print_density_matrix_summary(m)
    out = capsys.readouterr().out
    assert "(  0,  2) =  0.01000+0.02000j" in out


# --------------------------------------------------------------------------- #
# Reporter
# --------------------------------------------------------------------------- #
def test_reporter_levels_are_ordered():
    assert V_RESULT < V_SUMMARY < V_DETAIL < V_DEBUG


def test_reporter_default_level_prints_only_at_verbosity_0(capsys):
    r = Reporter(verbosity=V_RESULT, rank=0)
    r("always shown", level=V_RESULT)
    r("hidden", level=V_SUMMARY)
    out = capsys.readouterr().out
    assert out.strip() == "always shown"


def test_reporter_higher_verbosity_unlocks_higher_levels(capsys):
    r = Reporter(verbosity=V_DETAIL, rank=0)
    r("result", level=V_RESULT)
    r("summary", level=V_SUMMARY)
    r("detail", level=V_DETAIL)
    r("debug", level=V_DEBUG)
    out = capsys.readouterr().out
    assert "result" in out and "summary" in out and "detail" in out
    assert "debug" not in out


def test_reporter_nonzero_rank_never_prints(capsys):
    r = Reporter(verbosity=V_DEBUG, rank=1)
    r("should not appear", level=V_RESULT)
    assert capsys.readouterr().out == ""


def test_reporter_enabled_matches_call_gating():
    r = Reporter(verbosity=V_SUMMARY, rank=0)
    assert r.enabled(V_RESULT)
    assert r.enabled(V_SUMMARY)
    assert not r.enabled(V_DETAIL)
    r_other_rank = Reporter(verbosity=V_DEBUG, rank=2)
    assert not r_other_rank.enabled(V_RESULT)


def test_reporter_banner_and_rule_are_gated(capsys):
    r = Reporter(verbosity=V_RESULT, rank=0)
    r.banner("Title", level=V_SUMMARY)
    r.rule("Section", level=V_SUMMARY)
    assert capsys.readouterr().out == ""

    r = Reporter(verbosity=V_SUMMARY, rank=0)
    r.banner("Title", level=V_SUMMARY)
    out = capsys.readouterr().out
    assert "Title" in out and "=" * REPORT_WIDTH in out


def test_a_warning_is_printed_at_every_verbosity(capsys):
    Reporter(V_RESULT).warn("the basis is too small")
    Reporter(V_DEBUG, rank=1).warn("another rank")
    assert capsys.readouterr().out == "WARNING: the basis is too small\n"


@pytest.mark.mpi
def test_the_reporter_of_a_group_of_ranks_prints_on_the_first_rank_of_the_group(capsys):
    comm = MPI.COMM_WORLD
    alone = comm.Split(comm.rank)
    try:
        Reporter.on(alone, V_SUMMARY)("mine")
        Reporter.on(comm, V_SUMMARY)("ours")
        Reporter.on(None, True)("serial, and True counts as -v")
    finally:
        alone.Free()
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["mine", *(["ours"] if comm.rank == 0 else []), "serial, and True counts as -v"]
