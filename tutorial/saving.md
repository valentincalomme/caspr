# Save and load

<!-- code: tests/usage/test_saving.py:imports -->
```python
from caspr.core.requests import Example, Input, PlacedToken
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.saved import load_model, save_model
from caspr.experiments.settings import (
    AttentionSettings,
    FeatureSettings,
    GatedSettings,
    ModelSettings,
    TransformerSettings,
)
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training
```

To load a model, the library has to build it again first. So a model that you want to keep is built from settings:

<!-- code: tests/usage/test_saving.py:build -->
```python
examples = ten_pairs(build=SegmentInput())
vocabulary = Vocabulary.of(token for example in examples for token in example.tokens())
features = FeatureSettings(size=32, levels=1, merge=GatedSettings(kind="gated"), files={})
settings = ModelSettings(
    size=64,
    dropout=0.0,
    projection="tanh",
    segments="numbered",
    encoder=TransformerSettings(kind="transformer", layers=2, heads=4),
    reader=AttentionSettings(kind="attention", layers=1, heads=4),
)
predictor = Predictor(model=build_model(features, settings, vocabulary, seed=0), vocabulary=vocabulary)
```

Train `predictor.model` as in [training](training.md), or not, and save it. The file holds the weights, the vocabulary and the settings, so loading only needs the path.

<!-- code: tests/usage/test_saving.py:save -->
```python
save_model(folder / "small.pt", predictor, features, settings)
loaded = load_model(folder / "small.pt")

[request] = examples[0].requests()
assert loaded.predict(request) == predictor.predict(request)

entailment = request.candidates[0]
assert loaded.embedder(entailment).equal(predictor.embedder(entailment))
```

## Teach it something new

To train further, pass `loaded.model` and `loaded.vocabulary` to `Training`. The new examples can hold something that the model has never seen, such as a first text in Spanish:

<!-- code: tests/usage/test_saving.py:something-new -->
```python
spanish = Token(language="spanish")
whole_text = PlacedToken(token=spanish, start=0, end=request.input.length)
in_spanish = replace(request, input=Input(tokens=(*request.input.tokens, whole_text)))
vocabulary = loaded.vocabulary
assert not vocabulary.knows(spanish)

Training(
    model=loaded.model,
    examples=[Example.single(request=in_spanish, answer=entailment)],
    vocabulary=vocabulary,
    objective=RankingHinge(),
    course=RoundsByLength([in_spanish.input.length], batch_size=1, seed=0),
    rules=[],
    settings=FitSettings(rounds=1, seed=0, learning_rate=1e-3, weight_decay=0.05),
).run()

assert vocabulary.knows(spanish)
```

1. In the first Spanish example, Spanish is still unknown. It uses the average of all known languages, plus a part of its own.
2. Right after that step, Spanish gets its own row in the table. It starts with the vector it had, changed by what this example taught.
3. From the next Spanish example on, that row learns like any other.

A prediction adds nothing to the table.

A model with a part of your own, such as the equal gates in [the model](model.md), can't be saved like this, because no settings describe that part.

## A checkpoint is something else

A checkpoint is for training that was broken off. It also holds the state of the optimizer and the sampler, and needs the same `Training` to go on. See [break off and continue](training.md#break-off-and-continue).

## After an experiment

Every finished run of an [experiment](experiments.md) keeps its model in `runs/models`, under the name of the run. The command prints the path, and `load_model` reads it.

Next: [use your own data](data.md).
