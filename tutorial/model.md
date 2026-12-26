# The model

A model has five parts, and each can be replaced.

| Part | What it does |
|---|---|
| **Merge** | Turns every token and its features into one vector |
| **Connector** | Takes these vectors from the size of the features to the size of the model |
| **Encoder** | Reads the text, without knowing the task |
| **Reader** | Lets the task read the encoded text |
| **Projector** | Takes the result back to the size of the features. This is the **projection** |

The answer is the candidate that is nearest to the projection.

<!-- code: tests/usage/test_model.py:imports -->
```python
import torch
from torch import Tensor

from caspr.core.vocabulary import Vocabulary
from caspr.data.entailment import entailment_request
from caspr.data.features import Declare
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, Gates, LearnedGates
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
```

<!-- code: tests/usage/test_model.py:build -->
```python
def small_model(vocabulary: Vocabulary, *, gates: Gates) -> CasprModel:
    """Build a model with random weights."""
    size = 64
    return CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=32, gates=gates),
        connector=Connector(features=32, model=size),
        encoder=TransformerEncoder(size=size, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=size, layers=1, heads=4, dropout=0.0),
        projector=Projector(model=size, features=32),
    )
```

Here the features have size 32, and the model has size 64. The projection is compared with the candidates at the size of the features, so tokens can also be compared with each other without the model.

## Prepare the examples

Declare the features first, and make the vocabulary after that, so that it contains the features too.

<!-- code: tests/usage/test_model.py:examples -->
```python
declare = Declare(levels=1)
examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
vocabulary = Vocabulary.of(token for example in examples for token in example.request.tokens())
```

## Ask something

A `Predictor` holds a model and its vocabulary. This model has random weights, so its answer is a guess.

<!-- code: tests/usage/test_model.py:untrained -->
```python
torch.manual_seed(0)
model = small_model(vocabulary, gates=LearnedGates(size=32))
predictor = Predictor(model=model, vocabulary=vocabulary)

request = declare.request(entailment_request("a dog runs", "an animal runs", build=SegmentInput()))
prediction = predictor.predict(request)

assert prediction.answer in request.candidates
assert prediction.distances[prediction.answer] == min(prediction.distances.values())
```

A prediction has the distance to every candidate, and the answer is the smallest.

## Use your own part

Every part has a protocol: a class that says how the part is called, and nothing else. Anything that can be called in the same way fits, and doesn't have to inherit from something.

For example: do gates help at all? Compare them with gates that are always equal, so that every group counts as much as the token itself.

<!-- code: tests/usage/test_model.py:own-gates -->
```python
class EqualGates:
    """Counts everything equally."""

    def __call__(self, _: Tensor, roles: Tensor, __: Tensor, /) -> Tensor:
        """Return a 1 for every number of every source."""
        return roles.new_ones(len(roles), 2 * roles.shape[-1])

model = small_model(vocabulary, gates=EqualGates())
```

The same works for these:

| Protocol | In | Ready to use |
|---|---|---|
| `InputBuilder` | `caspr.data.segments` | `SegmentInput`, `LastSegmentInput` |
| `FeatureSource` | `caspr.data.features` | `DeclaredFeatures` |
| `Merge` | `caspr.model.identity` | `IdentityMerge`, `GatedMerge` |
| `Gates` | `caspr.model.merge` | `LearnedGates` |
| `Resize` | `caspr.model.connector` | `Connector`, `Projector` |
| `Encoder` | `caspr.model.encoder` | `TransformerEncoder` |
| `Reader` | `caspr.model.reader` | `AttentionReader` |
| `Objective` | `caspr.objective.hinge` | `RankingHinge` |
| `StopRule` | `caspr.training.stopping` | `NothingLeftToLearn`, `MaxExamples`, `MaxCompute`, `MaxHours` |
| `Sampler` | `caspr.data.samplers` | `UniformSampler`, `SizeSampler`, `AdaptiveSampler` |

Next: [train it](training.md).
