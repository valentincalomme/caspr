"""Tests of the reader."""

from dataclasses import replace

import pytest
import torch

from caspr.model.batch import Places
from caspr.model.reader import AttentionReader, MixedReader, Reader


@pytest.fixture(params=["attention", "mixed"])
def reader(request: pytest.FixtureRequest) -> Reader:
    """A tiny reader with random weights, in both versions."""
    attention = AttentionReader(size=16, layers=2, heads=2, dropout=0.0)
    return attention if request.param == "attention" else MixedReader(size=16, read=attention)


@pytest.fixture
def two_tasks() -> Places:
    """One task on the first character, one on the whole text."""
    return Places(
        starts=torch.tensor([[0, 0]]),
        ends=torch.tensor([[1, 3]]),
        segments=torch.tensor([[0, 0]]),
        offsets=torch.tensor([[0, 0]]),
        present=torch.tensor([[True, True]]),
    )


def at(start: int, end: int) -> Places:
    """The place of one task, in the first segment."""
    zero = torch.tensor([[0]])
    return Places(starts=zero + start, ends=zero + end, segments=zero, offsets=zero, present=zero == 0)


@pytest.mark.spec("READER-3")
def test_one_task_on_two_places(reader: Reader, two_tasks: Places, places: Places) -> None:
    """The position says what the task is about, so it changes what is read."""
    task = torch.randn(1, 1, 16).expand(1, 2, 16)
    read = reader(task, two_tasks, torch.randn(1, 4, 16), places, places.present[:, None])
    assert not torch.allclose(read[:, 0], read[:, 1])


@pytest.mark.spec("READER-2")
def test_filling_up_has_no_influence(reader: Reader, two_tasks: Places, places: Places, filled_up: Places) -> None:
    """A task doesn't read what isn't there."""
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 6, 16)
    torch.testing.assert_close(
        reader(tasks, two_tasks, encoded, filled_up, filled_up.present[:, None]),
        reader(tasks, two_tasks, encoded[:, :4], places, places.present[:, None]),
    )


@pytest.mark.spec("READER-4")
def test_tasks_do_not_influence_each_other(reader: Reader, two_tasks: Places, places: Places) -> None:
    """Another second task leaves the first one as it was."""
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 4, 16)
    other = torch.cat([tasks[:, :1], torch.randn(1, 1, 16)], dim=1)
    before, after = (
        reader(tasks, two_tasks, encoded, places, places.present[:, None]),
        reader(other, two_tasks, encoded, places, places.present[:, None]),
    )
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])


@pytest.mark.spec("READER-8")
def test_every_task_has_its_own_view(reader: Reader, places: Places) -> None:
    """The same task twice, of which only the second one may read the last token."""
    one = at(0, 1)
    twice = one.followed_by(one)
    task, encoded = torch.randn(1, 1, 16).expand(1, 2, 16), torch.randn(1, 4, 16)
    visible = torch.tensor([[[True, True, True, False], [True, True, True, True]]])
    before = reader(task, twice, encoded, places, visible)
    assert not torch.allclose(before[:, 0], before[:, 1])
    changed = encoded.clone()
    changed[0, 3] += 1
    after = reader(task, twice, changed, places, visible)
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])


@pytest.mark.spec("READER-7")
def test_mixing_uses_what_is_there_and_not_where(places: Places, moved: Places) -> None:
    """Seven positions further, the answer is the same. A place after the text covers nothing, and still works."""
    reader = MixedReader(size=16, read=AttentionReader(size=16, layers=1, heads=2, dropout=0.0))
    task, encoded = torch.randn(1, 1, 16), torch.randn(1, 4, 16)
    first, further = at(0, 1), at(7, 8)
    torch.testing.assert_close(
        reader(task, first, encoded, places, places.present[:, None]),
        reader(task, further, encoded, moved, moved.present[:, None]),
    )
    assert reader(task, further, encoded, places, places.present[:, None]).isfinite().all()
    second = encoded.clone()
    second[0, 1] += 1  # the character next to it is only read by attention
    assert not torch.allclose(
        reader(task, first, second, places, places.present[:, None]),
        reader(task, first, encoded, places, places.present[:, None]),
    )
    everything = replace(first, segments=first.segments - 1)
    torch.testing.assert_close(
        reader(task, everything, encoded, places, places.present[:, None]),
        reader(task, at(0, 3), encoded, places, places.present[:, None]),
    )
