# Add something new

A trained model can get a new label, language or task without starting over. There are five ways, and each changes more than the one before. This page tries all five on one new label.

<!-- code: tests/usage/test_adapting.py:imports -->
```python
from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment
from caspr.data.sources import ListSource
from caspr.experiments.run import run_all
from caspr.experiments.settings import Experiment, read_experiment
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker
```

The sentences are about food and animals. Later come others, about colors:

<!-- code: tests/usage/test_adapting.py:sentences -->
```python
FOOD = ("apple", "pear", "cake", "soup", "bread", "egg", "melon", "bean", "rice", "plum")
ANIMALS = ("dog", "cat", "horse", "bird", "cow", "sheep", "goat", "duck", "mouse", "lion")
COLORS = ("red", "blue", "green", "white", "black", "pink", "grey", "brown", "yellow", "purple")

KNOWN = [
    *({"text": f"I eat my {food}", "kind": "food"} for food in FOOD),
    *({"text": f"we see a {animal}", "kind": "animal"} for animal in ANIMALS),
]
NEW = [{"text": f"paint it {color}", "kind": "color"} for color in COLORS]


def corpus(name: str) -> Corpus:
    """The sentences with this name in the settings."""
    return Corpus(
        name=name,
        open=lambda: ListSource(NEW if name == "colors" else KNOWN),
        adapter=Adapter(segments=(TakeSegment(key="text", into="text"),), labels=(Take(key="kind", into="kind"),)),
    )
```

## A first model

It learns to tell food from animals:

<!-- code: tests/usage/kinds.toml -->
```toml
name = "kinds"
description = "A first model, which knows food and animals."
seed = 0
features = "none"
model = "tiny"
training = "short"

[override]
training.rounds = 60
training.learning_rate = 3e-3

[tasks.sampler]
kind = "everything"

[tasks.data.sentences]
source = "food and animals"
language = "en"
split = { train = 60, dev = 20, test = 20, seed = 0, stratified_by = "kind" }

[tasks.named.kind]
kind = "label"
data = "sentences"
concept = "kind"
metric = "accuracy"
```

A function does all runs of an [experiment](experiments.md) on these sentences:

<!-- code: tests/usage/test_adapting.py:do -->
```python
def do(experiment: Experiment, folder: Path) -> MemoryTracker:
    """Do all runs, on the sentences above."""
    tracker = MemoryTracker()
    run_all(
        experiment,
        version=Version(commit="none", code="tutorial", trial=False),
        tracker=tracker,
        folder=folder,
        read=lambda data, needs: corpus(data.source).read(data.split, needs=needs),
    )
    return tracker
```

The model of the run is kept, and gets a name:

<!-- code: tests/usage/test_adapting.py:first -->
```python
[run] = do(read_experiment(settings / "kinds.toml"), folder).finished("kinds")
shutil.copy(folder / "models" / f"{run.run_id}.pt", "kinds.pt")
```

## Five ways to add a color

One file holds all five. Each is a version, which is a set of settings that change together:

<!-- code: tests/usage/colors.toml -->
```toml
name = "colors"
description = "How much has to change before the first model knows a new kind?"
training = "short"

[tasks.sampler]
kind = "everything"

[tasks.data.sentences]
source = "food and animals"
language = "en"
split = { train = 60, dev = 20, test = 20, seed = 0, stratified_by = "kind" }

[tasks.data.new_sentences]
source = "colors"
language = "en"
split = { train = 60, dev = 20, test = 20, seed = 0 }

[tasks.named.kind]             # what the model knew. It is only tested
kind = "label"
data = "sentences"
concept = "kind"
metric = "accuracy"
train_records = 0

[tasks.named.new_kind]
kind = "label"
data = "new_sentences"
concept = "kind"
candidates = ["food", "animal", "color"]
metric = "accuracy"
train_records = 4

[versions.declared]            # the new label is only a candidate, and nothing is trained
features.checkpoint = "kinds.pt"
model.checkpoint = "kinds.pt"
training.rounds = 0

[versions.placed]              # it lies where the examples of it are, and nothing is trained
features = { checkpoint = "kinds.pt", new_answers = "averaged" }
model.checkpoint = "kinds.pt"
training.rounds = 0

[versions.tokens]              # only the embeddings of what is new are trained
features = { checkpoint = "kinds.pt", new_answers = "averaged", frozen = "known" }
model = { checkpoint = "kinds.pt", frozen = ["connector", "encoder", "reader", "projector"] }
training.rounds = 60

[versions.everything]          # the whole model is trained further
features.checkpoint = "kinds.pt"
model.checkpoint = "kinds.pt"
training.rounds = 60

[versions.from_scratch]        # a new model, on the new examples only
features = "none"
model = "tiny"
training.rounds = 60

[sweep]
seed = [0, 1]
```

| Version | What changes in the model | Training |
|---|---|---|
| `declared` | Nothing. The new label is a candidate, with the features that you declare | None |
| `placed` | One row is added for the new label. Its vector lies on the average of what the model makes of its four examples | None |
| `tokens` | Only the rows of what is new, such as the label and letters that it never saw | On the new examples |
| `everything` | Everything | On the new examples |
| `from_scratch` | There is no old model | On the new examples |

With `train_records = 0`, the old task isn't trained on. It is still tested, so the table shows what the model forgets.

<!-- code: tests/usage/test_adapting.py:steps -->
```python
experiment = read_experiment(settings / "colors.toml")
assert experiment.swept == ("version", "seed")
assert experiment.labels[0] == ("declared", "0")

runs = do(experiment, folder).finished("colors")
table = tables(experiment, runs)
```

The table has a column for each task. With so few sentences the scores mean little, but one thing holds for any data: the first two versions give the same answers to the old task as before, because nothing that it uses has changed. The same goes for `tokens`, unless a text holds a letter that the model never saw.

<!-- code: tests/usage/test_adapting.py:unchanged -->
```python
known = {labels: run.scores["kind/test"] for labels, run in zip(experiment.labels, runs, strict=True)}
assert known["declared", "0"] == known["placed", "0"] == known["tokens", "0"] == run.scores["kind/test"]
```

`everything` can change these answers. To keep them, let the old task train on some of its records too, such as `train_records = 100`.

> **Placing only works for answers**
>
> A new task is never an answer, so there are no examples of where it should lie. Declare its features and train its token.
