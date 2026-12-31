"""``GS_NUM_WANTED`` reaches the sizing of the ground state's cap, in every driver.

The window solve of a ground state with many states takes more memory for each determinant. The number of states on the
final basis is not known beforehand; a user who knows it from an earlier run can say so.
"""

from pathlib import Path

import pytest

from impurityModel.ed import config, dc_gap, dc_occupation, dc_peak, dc_sector_context, memory_estimate
from impurityModel.ed.node_memory import MemoryLimit


@pytest.fixture(autouse=True)
def _no_inherited_knob(monkeypatch):
    """An env-backed knob makes its own tests non-hermetic; clear it."""
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)


def _gs_cap(num_wanted):
    """The auto ground-state cap at production's rank count (256) and room (half of 5 GiB)."""
    return memory_estimate._largest_fitting(
        lambda n: memory_estimate.estimate_gs_peak_bytes(n, 58, 256, 100, num_wanted=num_wanted) <= 0.5 * 5.0 * 2**30
    )


def test_unset_resolves_to_none_so_todays_behaviour_is_unchanged():
    assert memory_estimate.resolve_gs_num_wanted() is None
    assert config.GS_NUM_WANTED.default is None, "a default would silently resize every cap"


def test_a_set_value_is_resolved(monkeypatch):
    monkeypatch.setenv("GS_NUM_WANTED", "105")
    assert memory_estimate.resolve_gs_num_wanted() == 105


def test_every_driver_honours_it_through_the_one_resolver(monkeypatch):
    """What regressed before was the *argument*: the parameter existed and one driver never passed
    it. Every driver, the double-counting search included, now sizes through `resolve_cap_policy`,
    which reads the knob itself -- so setting it must change the cap they all get."""
    src = "".join(Path(m.__file__).read_text() for m in (dc_sector_context, dc_peak, dc_gap, dc_occupation))
    assert src.count("resolve_cap_policy(") == 2
    room = MemoryLimit(1, free=5 * 2**30, growth=5 * 2**29)
    monkeypatch.setattr(memory_estimate, "settle_memory_limit", lambda comm: room)
    unset, _ = memory_estimate.resolve_cap_policy(None, 58, log="never")
    monkeypatch.setenv("GS_NUM_WANTED", "105")
    supplied, _ = memory_estimate.resolve_cap_policy(None, 58, log="never")
    assert supplied.gs < unset.gs


def test_supplying_it_shrinks_the_suggested_cap():
    """At the rank count and with the room of the SrMnO3 runs, whose window came to hold 105 states."""
    unset = _gs_cap(num_wanted=None)
    supplied = _gs_cap(num_wanted=105)

    assert supplied < unset
    assert unset / supplied > 1.3, f"expected a materially smaller cap, got {unset / supplied:.2f}x"
