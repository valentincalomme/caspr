"""Training on several tasks at once. Shown in tutorial/several-tasks.md."""

# --8<-- [start:imports]
from caspr.data.few_words import few_words, split_of
from caspr.data.mix import MixedTasks
from caspr.data.samplers import AdaptiveSampler, Rounds, TaskExamples, UniformSampler
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.data.word_pairs import KIND_OF, TRANSLATION, PairMaker

# --8<-- [end:imports]


def test_make_a_task_from_words() -> None:
    """A lexicon and a relation give examples."""
    # --8<-- [start:word-pairs]
    maker = PairMaker(build=SegmentInput(), split_of=split_of, others_per_yes=1, seed=0)
    translation = maker.examples(few_words(), TRANSLATION)
    is_a = maker.examples(few_words(), KIND_OF)

    example = translation.splits["train"][0]
    [request] = example.requests()
    assert str(request.task.token) == "task:translation"
    assert {str(token) for token in request.candidates} == {"answer:yes", "answer:no"}
    # --8<-- [end:word-pairs]
    assert is_a.splits["train"]


def test_mix_tasks() -> None:
    """A sampler says which task fills which place in a batch."""
    maker = PairMaker(build=SegmentInput(), split_of=split_of, others_per_yes=1, seed=0)
    translation = maker.examples(few_words(), TRANSLATION)
    # --8<-- [start:mix]
    tasks = {"entailment": ten_pairs(build=SegmentInput()), "translation": translation.splits["train"]}
    examples = [example for own in tasks.values() for example in own]

    counts = [TaskExamples(name=name, count=len(own)) for name, own in tasks.items()]
    rounds = Rounds(seed=0, steps=5, batch_size=4)
    course = MixedTasks(
        tasks=counts,
        lengths=[example.input.length for example in examples],
        sampler=UniformSampler(tasks=counts, rounds=rounds),
        rounds=rounds,
    )
    # --8<-- [end:mix]
    # --8<-- [start:plan]
    drawn = [examples[position].targets[0].task.token.value for batch in course.plan(0) for position in batch]

    assert drawn.count("entailment") == 10
    assert drawn.count("translation") == 10
    # --8<-- [end:plan]


def test_draw_more_of_what_still_changes() -> None:
    """The adaptive sampler looks at the answers on a few examples that are kept apart."""
    # --8<-- [start:adaptive]
    counts = [TaskExamples(name=name, count=100, watched=4) for name in ("entailment", "translation")]
    sampler = AdaptiveSampler(tasks=counts, rounds=Rounds(seed=0, steps=5, batch_size=4), minimum_share=0.33)

    sampler.observe({"entailment": ["yes", "yes", "no", "no"], "translation": ["yes", "yes", "no", "no"]})
    sampler.observe({"entailment": ["no", "no", "yes", "yes"], "translation": ["yes", "yes", "no", "no"]})

    shares = sampler.plan(2).shares
    assert shares["entailment"] > shares["translation"] > 0.33 / 2
    # --8<-- [end:adaptive]
