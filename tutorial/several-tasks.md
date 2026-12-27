# Several tasks at once

One model can learn several tasks together. The model stays the same, because a task is only another token.

<!-- code: tests/usage/test_several_tasks.py:imports -->
```python
from caspr.data.few_words import few_words, split_of
from caspr.data.mix import MixedTasks
from caspr.data.samplers import AdaptiveSampler, Rounds, TaskExamples, UniformSampler
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.data.word_pairs import KIND_OF, TRANSLATION, PairMaker
```

## Tasks about words

A `Lexicon` has words, what they mean, and which meanings are broader than others. `few_words()` is a small one with nine concepts in English and Dutch. A `PairMaker` turns it into yes or no examples.

<!-- code: tests/usage/test_several_tasks.py:word-pairs -->
```python
maker = PairMaker(build=SegmentInput(), split_of=split_of, others_per_yes=1, seed=0)
translation = maker.examples(few_words(), TRANSLATION)
is_a = maker.examples(few_words(), KIND_OF)

example = translation.splits["train"][0]
[request] = example.requests()
assert str(request.task.token) == "task:translation"
assert {str(token) for token in request.candidates} == {"answer:yes", "answer:no"}
```

"Is this a translation?" and "is this a kind of that?" use the same code with another relation.

## Mix them

Put all examples in one list, one task after the other. A **sampler** decides how often each task is drawn.

<!-- code: tests/usage/test_several_tasks.py:mix -->
```python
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
```

Pass this `course` to `Training` instead of `RoundsByLength`. With `UniformSampler`, both tasks get half of the 20 places:

<!-- code: tests/usage/test_several_tasks.py:plan -->
```python
drawn = [examples[position].targets[0].task.token.value for batch in course.plan(0) for position in batch]

assert drawn.count("entailment") == 10
assert drawn.count("translation") == 10
```

`SizeSampler` gives every example the same chance, so a large task is drawn more often.

## Draw more of what still changes

`AdaptiveSampler` keeps a few examples of every task apart, and looks at the answers after every round. A task whose answers still change is drawn more often. Here all answers on entailment changed, and none on translation:

<!-- code: tests/usage/test_several_tasks.py:adaptive -->
```python
counts = [TaskExamples(name=name, count=100, watched=4) for name in ("entailment", "translation")]
sampler = AdaptiveSampler(tasks=counts, rounds=Rounds(seed=0, steps=5, batch_size=4), minimum_share=0.33)

sampler.observe({"entailment": ["yes", "yes", "no", "no"], "translation": ["yes", "yes", "no", "no"]})
sampler.observe({"entailment": ["no", "no", "yes", "yes"], "translation": ["yes", "yes", "no", "no"]})

shares = sampler.plan(2).shares
assert shares["entailment"] > shares["translation"] > 0.33 / 2
```

Every task keeps a minimum, here 0.33 of an equal share, so none is forgotten. `MixedTasks` calls `observe` for you during training.

Next: [run an experiment](experiments.md).
