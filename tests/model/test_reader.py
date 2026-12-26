"""Tests of the reader."""

import pytest
import torch

from caspr.model.batch import Places
from caspr.model.reader import AttentionReader


@pytest.fixture
def reader() -> AttentionReader:
    """A tiny reader with random weights."""
    return AttentionReader(size=16, layers=2, heads=2, dropout=0.0)


@pytest.fixture
def two_tasks() -> Places:
    """One task on the first character, one on the whole text."""
    return Places(starts=torch.tensor([[0, 0]]), ends=torch.tensor([[1, 3]]), present=torch.tensor([[True, True]]))


@pytest.mark.spec("READER-3")
def test_one_task_on_two_places(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """The position says what the task is about, so it changes the projection."""
    task = torch.randn(1, 1, 16).expand(1, 2, 16)
    projections = reader(task, two_tasks, torch.randn(1, 4, 16), places)
    assert not torch.allclose(projections[:, 0], projections[:, 1])


@pytest.mark.spec("READER-2")
def test_filling_up_has_no_influence(
    reader: AttentionReader, two_tasks: Places, places: Places, filled_up: Places
) -> None:
    """A task doesn't read what isn't there."""
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 6, 16)
    torch.testing.assert_close(
        reader(tasks, two_tasks, encoded, filled_up), reader(tasks, two_tasks, encoded[:, :4], places)
    )


@pytest.mark.spec("READER-4")
def test_tasks_do_not_influence_each_other(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """Another second task leaves the first projection as it was."""
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 4, 16)
    other = torch.cat([tasks[:, :1], torch.randn(1, 1, 16)], dim=1)
    before, after = reader(tasks, two_tasks, encoded, places), reader(other, two_tasks, encoded, places)
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])


@pytest.mark.spec("READER-1")
def test_a_projection_is_not_limited(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """Making the last weights ten times as large makes the projection ten times as large."""
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 4, 16)
    before = reader(tasks, two_tasks, encoded, places)
    for weights in reader.out[1].parameters():
        weights.data *= 10
    torch.testing.assert_close(reader(tasks, two_tasks, encoded, places), 10 * before)


@pytest.mark.spec("READER-6")
def test_a_projection_can_be_limited(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """It is the tanh of what the same weights give without a limit."""
    limited = AttentionReader(size=16, layers=2, heads=2, dropout=0.0, limited=True)
    limited.load_state_dict(reader.state_dict())
    tasks, encoded = torch.randn(1, 2, 16), torch.randn(1, 4, 16)
    free = reader(tasks, two_tasks, encoded, places)
    torch.testing.assert_close(limited(tasks, two_tasks, encoded, places), free.tanh())
