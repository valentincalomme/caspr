"""Tests of the samplers. A round has 5 steps of 8 places, unless a test needs another length."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data.samplers import (
    AdaptiveSampler,
    GivenSampler,
    Plan,
    Rounds,
    Sampler,
    SizeSampler,
    TaskExamples,
    UniformSampler,
)

NLI = TaskExamples(name="nli", count=100, watched=4)
WORDS = TaskExamples(name="words", count=50, watched=4)
TINY = TaskExamples(name="tiny", count=6)
TASKS = (NLI, WORDS, TINY)
ROUNDS = Rounds(seed=1, steps=5, batch_size=8)
THIRD = 1 / 3


def adaptive(
    *, tasks: Sequence[TaskExamples] = TASKS, rounds: Rounds = ROUNDS, minimum_share: float = THIRD
) -> AdaptiveSampler:
    """An adaptive sampler."""
    return AdaptiveSampler(tasks=tasks, rounds=rounds, minimum_share=minimum_share)


def uniform(*, tasks: Sequence[TaskExamples] = TASKS, rounds: Rounds = ROUNDS) -> Sampler:
    """A uniform sampler."""
    return UniformSampler(tasks=tasks, rounds=rounds)


def by_size(*, tasks: Sequence[TaskExamples] = TASKS, rounds: Rounds = ROUNDS) -> Sampler:
    """A sampler that follows the size of the tasks."""
    return SizeSampler(tasks=tasks, rounds=rounds)


def given_weights(*, tasks: Sequence[TaskExamples] = TASKS, rounds: Rounds = ROUNDS) -> Sampler:
    """A sampler that is told how often every task comes up."""
    weights = {"nli": 5, "words": 3, "tiny": 2}
    return GivenSampler(tasks=tasks, rounds=rounds, weights={task.name: weights[task.name] for task in tasks})


type Make = Callable[..., Sampler]
every_sampler = pytest.mark.parametrize("make", [adaptive, uniform, by_size, given_weights])


def looks(*, nli: int, words: int) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Two looks at four watched examples per task, between which this many answers change."""
    before = {"nli": list("aaaa"), "words": list("aaaa"), "tiny": list("aaaa")}
    after = {
        "nli": list("b" * nli + "a" * (4 - nli)),
        "words": list("b" * words + "a" * (4 - words)),
        "tiny": ["b"] * 4,
    }
    return before, after


def shares_after(sampler: Sampler, *answers: Mapping[str, Sequence[str]]) -> Mapping[str, float]:
    """The shares of the next round, after these looks."""
    for look in answers:
        sampler.observe(look)
    return sampler.plan(0).shares


def drawn(plans: Sequence[Plan], task: TaskExamples) -> list[int]:
    """The examples of one task, in the order in which they come up."""
    return [draw.example for plan in plans for step in plan.steps for draw in step if draw.task == task.name]


@every_sampler
@pytest.mark.spec("SAMPLER-1")
def test_the_same_seed_gives_the_same_plan(make: Make) -> None:
    """Another seed, or another round, gives another one."""
    first, again = make(), make()
    for sampler in (first, again):
        for look in looks(nli=3, words=1):
            sampler.observe(look)
    plans = [first.plan(0), first.plan(1)]
    assert [again.plan(0), again.plan(1)] == plans
    assert plans[0].steps != plans[1].steps
    assert make(rounds=Rounds(seed=2, steps=5, batch_size=8)).plan(0).steps != make().plan(0).steps


@every_sampler
@pytest.mark.spec("SAMPLER-2")
def test_a_restored_sampler_continues_as_if_nothing_happened(make: Make) -> None:
    """Stopped after a round and a look, then two more rounds."""
    unbroken, (before, after) = make(), looks(nli=3, words=1)
    unbroken.observe(before)
    unbroken.plan(0)
    state = unbroken.state()
    restored = make()
    restored.restore(state)
    for round_number in (1, 2):
        unbroken.observe(after)
        restored.observe(after)
        assert restored.plan(round_number) == unbroken.plan(round_number)
    late = make()
    late.restore(state)
    assert late.state() == state


@pytest.mark.spec("SAMPLER-3")
def test_every_sampler_draws_the_same_examples() -> None:
    """The tenth example of a task is the same one, however often the task comes up. Also without the other tasks."""
    samplers = [adaptive(minimum_share=0.1), uniform(), by_size(), given_weights(), uniform(tasks=[NLI])]
    for look in looks(nli=0, words=4):
        samplers[0].observe(look)
    orders = [drawn([sampler.plan(i) for i in range(4)], NLI) for sampler in samplers]
    shortest = min(map(len, orders))
    assert len(set(map(len, orders))) > 1
    assert all(order[:shortest] == orders[0][:shortest] for order in orders)


@pytest.mark.spec("SAMPLER-4")
def test_a_look_only_changes_the_next_round() -> None:
    """A plan is made for a whole round, with one set of shares."""
    sampler = adaptive()
    plan = sampler.plan(0)
    shares, steps = dict(plan.shares), plan.steps
    after = shares_after(sampler, *looks(nli=4, words=0))
    assert (plan.shares, plan.steps) == (shares, steps)
    assert after != shares


@pytest.mark.spec("SAMPLER-5")
@given(nli=st.integers(0, 4), words=st.integers(0, 4))
def test_more_changes_give_a_larger_share(nli: int, words: int) -> None:
    """A task that is still being learned comes up more often."""
    shares = shares_after(adaptive(), *looks(nli=nli, words=words))
    assert (shares["nli"] > shares["words"]) == (nli > words)
    assert (shares["nli"] < shares["words"]) == (nli < words)


@pytest.mark.spec("SAMPLER-6")
@given(changes=st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4)), max_size=8), minimum=st.floats(0.05, 1))
def test_nobody_gets_less_than_the_minimum(changes: list[tuple[int, int]], minimum: float) -> None:
    """A solved task still comes up, so that it is not forgotten. The shares are always complete."""
    sampler = adaptive(minimum_share=minimum)
    for nli, words in changes:
        shares = shares_after(sampler, *looks(nli=nli, words=words))
        assert min(shares.values()) >= minimum / 3 - 1e-9
        assert sum(shares.values()) == pytest.approx(1)


@pytest.mark.spec("SAMPLER-7")
def test_a_task_that_is_not_watched_has_a_fixed_share() -> None:
    """All its answers change, and it still gets the minimum. The others divide the rest."""
    shares = shares_after(adaptive(), *looks(nli=0, words=0))
    assert shares["tiny"] == pytest.approx(THIRD / 3)
    assert shares["nli"] == shares["words"] == pytest.approx((1 - THIRD / 3) / 2)


@pytest.mark.spec("SAMPLER-7")
def test_tasks_share_equally_if_none_is_watched() -> None:
    """Otherwise part of every batch would stay empty."""
    other = TaskExamples(name="other", count=5)
    assert adaptive(tasks=[TINY, other]).plan(0).shares == {"tiny": 0.5, "other": 0.5}


@every_sampler
@pytest.mark.spec("SAMPLER-8")
def test_watched_examples_are_not_trained_on(make: Make) -> None:
    """Three times around, and only the others come up."""
    sampler = make(tasks=[WORDS])
    examples = set(drawn([sampler.plan(i) for i in range(4)], WORDS))
    watched = set(WORDS.watch(seed=ROUNDS.seed))
    assert len(watched) == 4
    assert examples | watched == set(range(50))
    assert not examples & watched


@pytest.mark.spec("SAMPLER-9")
def test_uniform_ignores_size_and_answers() -> None:
    """The first of the two that adaptive mixing is compared with."""
    assert set(shares_after(uniform(), *looks(nli=4, words=0)).values()) == {THIRD}


@pytest.mark.spec("SAMPLER-10")
def test_by_size_follows_the_number_of_training_examples() -> None:
    """96, 46 and 6 examples to train on."""
    shares = shares_after(by_size(), *looks(nli=4, words=0))
    assert shares == {"nli": 96 / 148, "words": 46 / 148, "tiny": 6 / 148}


@pytest.mark.spec("SAMPLER-10")
def test_by_size_can_be_softened() -> None:
    """With an exponent of a half, 96 examples count four times as much as 6. With 0, size doesn't matter."""
    half = SizeSampler(tasks=[NLI, TINY], rounds=ROUNDS, exponent=0.5)
    assert half.plan(0).shares == pytest.approx({"nli": 0.8, "tiny": 0.2})
    assert SizeSampler(tasks=TASKS, rounds=ROUNDS, exponent=0).plan(0).shares == pytest.approx(
        dict.fromkeys(("nli", "words", "tiny"), THIRD)
    )


@pytest.mark.spec("SAMPLER-15")
def test_given_weights_are_followed() -> None:
    """Whatever the size of the tasks. Every task needs one."""
    assert given_weights().plan(0).shares == pytest.approx({"nli": 0.5, "words": 0.3, "tiny": 0.2})
    wrong: list[Mapping[str, float]] = [
        {"nli": 1, "words": 1},
        {"nli": 1, "words": 0, "tiny": 1},
        {"nli": 1, "words": 1, "typo": 1},
    ]
    for weights in wrong:
        with pytest.raises(ValueError, match="every task needs a weight above 0"):
            GivenSampler(tasks=TASKS, rounds=ROUNDS, weights=weights)


@every_sampler
@pytest.mark.spec("SAMPLER-12")
@given(seed=st.integers(0, 1000), steps=st.integers(1, 5), batch_size=st.integers(1, 9))
def test_a_round_follows_the_shares(make: Make, seed: int, steps: int, batch_size: int) -> None:
    """Every place is filled, and no task is more than one place off."""
    plan = make(rounds=Rounds(seed=seed, steps=steps, batch_size=batch_size)).plan(0)
    assert [len(step) for step in plan.steps] == [batch_size] * steps
    counts = Counter(draw.task for step in plan.steps for draw in step)
    assert all(abs(counts[name] - share * steps * batch_size) < 1 + 1e-6 for name, share in plan.shares.items())


@pytest.mark.spec("SAMPLER-13")
def test_every_example_has_its_turn() -> None:
    """Six examples in every six draws, and another order the next time around."""
    order = [TINY.draw(number, seed=1) for number in range(600)]
    rounds = [tuple(order[i : i + 6]) for i in range(0, 600, 6)]
    assert all(sorted(one) == list(range(6)) for one in rounds)
    assert len(set(rounds)) > 50


@pytest.mark.spec("SAMPLER-14")
def test_the_start_is_equal() -> None:
    """After one look there is nothing to compare with yet."""
    before, _ = looks(nli=0, words=0)
    sampler = adaptive()
    shares = shares_after(sampler)
    assert shares["nli"] == shares["words"]
    assert shares_after(sampler, before) == shares


@pytest.mark.parametrize("watched", [-1, 5, 6])
def test_a_task_needs_something_to_train_on(watched: int) -> None:
    """Watching everything leaves nothing."""
    with pytest.raises(ValueError, match="can't be watched"):
        TaskExamples(name="tiny", count=5, watched=watched)


@pytest.mark.parametrize("tasks", [(), (NLI, NLI)])
def test_tasks_have_different_names(tasks: Sequence[TaskExamples]) -> None:
    """Two tasks with one name would get one share."""
    with pytest.raises(ValueError, match="different names"):
        uniform(tasks=tasks)


@pytest.mark.parametrize("minimum_share", [0, 1.1])
def test_the_minimum_has_a_range(minimum_share: float) -> None:
    """Without a minimum a task can be forgotten, and above an equal share there isn't enough for everyone."""
    with pytest.raises(ValueError, match="part of an equal share"):
        adaptive(minimum_share=minimum_share)
