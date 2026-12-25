"""Tests of mixing tasks, with 6 examples of one task and 4 of another in one list."""

from collections.abc import Mapping, Sequence
from typing import override

import pytest

from caspr.data.mix import MixedTasks
from caspr.data.samplers import AdaptiveSampler, Rounds, Sampler, TaskExamples, UniformSampler

TASKS = [TaskExamples(name="nli", count=6, watched=2), TaskExamples(name="words", count=4, watched=1)]
ROUNDS = Rounds(seed=0, steps=3, batch_size=4)
LENGTHS = [9, 8, 7, 6, 5, 4, 3, 2, 1, 10]


def mixed(sampler: Sampler | None = None) -> MixedTasks:
    """Both tasks, uniformly unless told otherwise."""
    sampler = sampler or UniformSampler(tasks=TASKS, rounds=ROUNDS)
    return MixedTasks(tasks=TASKS, lengths=LENGTHS, sampler=sampler, rounds=ROUNDS)


class Listening(UniformSampler):
    """Keeps the answers it was told."""

    told: Mapping[str, Sequence[str]] = {}

    @override
    def observe(self, answers: Mapping[str, Sequence[str]], /) -> None:
        """Keep the last ones."""
        self.told = answers


@pytest.mark.spec("MIX-1")
def test_a_plan_is_that_of_the_sampler() -> None:
    """The examples of the second task come after the six of the first. Here every batch has some of both."""
    expected = UniformSampler(tasks=TASKS, rounds=ROUNDS).plan(0)
    start = {"nli": 0, "words": 6}
    batches = mixed().plan(0)
    assert batches == [[start[draw.task] + draw.example for draw in step] for step in expected.steps]
    assert len(batches) == mixed().steps == 3
    assert sum(position < 6 for batch in batches for position in batch) == 6


@pytest.mark.spec("MIX-2", "MIX-3")
def test_watched_examples_are_kept_apart() -> None:
    """Three are watched, and the other seven are everything there is to train on."""
    mix = mixed()
    everything = [position for batch in mix.everything() for position in batch]
    assert len(mix.watched) == 3
    assert sorted([*everything, *mix.watched]) == list(range(10))
    assert [LENGTHS[position] for position in everything] == sorted(LENGTHS[position] for position in everything)
    assert not set(mix.watched) & {position for number in range(9) for batch in mix.plan(number) for position in batch}


@pytest.mark.spec("MIX-4")
def test_answers_reach_the_sampler_per_task() -> None:
    """In the order of the watched examples."""
    sampler = Listening(tasks=TASKS, rounds=ROUNDS)
    mixed(sampler).observe(["a", "b", "c"])
    assert sampler.told == {"nli": ["a", "b"], "words": ["c"]}


@pytest.mark.spec("MIX-5")
def test_a_mix_goes_on_where_it_was() -> None:
    """The memory of the adaptive sampler comes along."""

    def adaptive() -> MixedTasks:
        return mixed(AdaptiveSampler(tasks=TASKS, rounds=ROUNDS, minimum_share=0.3, watch_from=1))

    first, second = adaptive(), adaptive()
    for number, answers in enumerate(("abc", "abd", "abe")):
        first.plan(number)
        first.observe(list(answers))
    second.restore(first.state())
    assert second.plan(3) == first.plan(3)
    assert second.state() == first.state()


def test_the_list_has_to_fit_the_tasks() -> None:
    """Otherwise a position would belong to another task."""
    with pytest.raises(ValueError, match="the tasks have 10 examples, and the list has 9"):
        MixedTasks(tasks=TASKS, lengths=LENGTHS[1:], sampler=UniformSampler(tasks=TASKS, rounds=ROUNDS), rounds=ROUNDS)
