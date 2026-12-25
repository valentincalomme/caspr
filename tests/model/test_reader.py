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


@pytest.mark.spec("READER-1", "READER-3")
def test_one_task_on_two_places(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """The position says what the task is about, so it changes the projection."""
    task = torch.randn(1, 1, 16).expand(1, 2, 16)
    projections = reader(task, two_tasks, torch.randn(1, 4, 16), places)
    torch.testing.assert_close(projections.norm(dim=-1), torch.ones(1, 2))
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


@pytest.mark.spec("READER-5")
def test_the_layers_get_numbers_of_about_one(reader: AttentionReader, two_tasks: Places, places: Places) -> None:
    """A vector of length 1 and size 16 has length 4 when it reaches the first layer."""
    seen: list[torch.Tensor] = []
    reader.layers[0].register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    vectors = torch.nn.functional.normalize(torch.randn(1, 2, 16), dim=-1)
    reader(vectors, two_tasks, torch.randn(1, 4, 16), places)
    torch.testing.assert_close(seen[0].norm(dim=-1), torch.full((1, 2), 4.0))
