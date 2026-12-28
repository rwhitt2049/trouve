import numpy as np
import numpy.testing as npt
import pytest

import trouve
from trouve.events import Events, Occurrence
from trouve.transformations import offset_events


@pytest.fixture
def reference_array():
    return np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1])


@pytest.fixture
def reference_events(reference_array):
    return trouve.find_events(reference_array, period=1, name="reference")


def test_reference_events(reference_events, reference_array):
    expected = Events(
        starts=np.array([1, 7, 10]),
        stops=np.array([4, 9, 12]),
        period=1,
        name="test",
        condition_size=len(reference_array),
    )

    assert reference_events == expected


@pytest.mark.parametrize("index", [0, 1, -1, -3])
def test_integer_index_returns_occurrence(reference_events, index):
    occurrence = reference_events[index]
    assert isinstance(occurrence, Occurrence)
    assert occurrence == list(reference_events)[index]


@pytest.mark.parametrize(
    "key", [slice(None), slice(1, 2), slice(1, 1), slice(None, None, -2)]
)
def test_slice_selects_events_on_original_timeline(reference_array, key):
    events = trouve.find_events(reference_array, period=0.5, name="pulses")
    selected = events[key]
    expected = list(events)[key]

    assert isinstance(selected, Events)
    assert selected is not events
    assert selected.name == events.name
    assert list(selected) == expected
    mask = np.zeros_like(reference_array)
    for occurrence in expected:
        mask[occurrence.slice] = 1
    npt.assert_array_equal(selected.to_array(), mask)


def test_offsetting_slice_leaves_original_unchanged(reference_events, reference_array):
    selected = reference_events[:1]
    offset_events(-1, 1)(selected)
    assert selected[0].slice == slice(0, 5)
    npt.assert_array_equal(reference_events.to_array(), reference_array)


def test_events_to_array(reference_events, reference_array):
    actual = reference_events.to_array()
    expected = reference_array
    npt.assert_equal(
        actual, expected, err_msg="Converting events to array don't match expected"
    )

    expected = reference_array.copy()
    expected[expected == 0] = 5
    expected[expected == 1] = 3

    npt.assert_equal(
        reference_events.to_array(5, 3),
        expected,
        err_msg="Converting events to array with options don't match expected",
    )
    assert isinstance(reference_events.to_array(), np.ndarray)


def test_events_durations(reference_events):
    expected = np.array([3, 2, 2])
    actual = reference_events.durations
    npt.assert_equal(actual, expected)


def test_str_with_no_events():
    events = trouve.find_events(np.zeros(5, dtype=bool), period=1, name="empty")
    summary = str(events)
    assert "empty" in summary
    assert "Number of events: 0" in summary


def test_eq_with_different_number_of_events():
    two_events = trouve.find_events(np.array([0, 1, 0, 1, 0, 0]), period=1)
    three_events = trouve.find_events(np.array([1, 0, 1, 0, 1, 0]), period=1)
    assert two_events != three_events
    assert not (two_events == three_events)


@pytest.mark.parametrize("other", [5, None, "events", np.array([1, 7, 10])])
def test_eq_with_non_events(reference_events, other):
    assert not (reference_events == other)
    assert reference_events != other
