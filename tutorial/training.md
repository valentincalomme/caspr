# Training

<!-- code: tests/usage/test_training.py:imports -->
```python
import torch

from caspr.core.vocabulary import Vocabulary
from caspr.data.entailment import ENTAILMENT, entailment_request
from caspr.data.features import Declare
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.evaluation.scores import MostCommonAnswer, accuracy
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training
from caspr.training.stopping import MaxExamples, NothingLeftToLearn
```

The examples are the same ten pairs as on the previous page.

<!-- code: tests/usage/test_training.py:examples -->
```python
declare = Declare(levels=1)
examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
```

## Put it together

`Training` takes the model and everything that decides how it learns.

<!-- code: tests/usage/test_training.py:training -->
```python
def small_training(*, rounds: int) -> Training:
    """Prepare to train a small model on the ten pairs."""
    vocabulary = Vocabulary()  # empty. Training adds what it meets
    torch.manual_seed(0)
    model = CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=64, gates=LearnedGates(size=64)),
        connector=Connector(features=64, model=64),
        encoder=TransformerEncoder(size=64, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=64, layers=1, heads=4, dropout=0.0),
        projector=Projector(model=64, features=64),
    )
    return Training(
        model=model,
        examples=examples,
        vocabulary=vocabulary,
        objective=RankingHinge(),
        course=RoundsByLength([example.input.length for example in examples], batch_size=4, seed=0),
        rules=[NothingLeftToLearn()],
        settings=FitSettings(rounds=rounds, seed=0, learning_rate=1e-3, weight_decay=0.05),
    )
```

- **`objective`** says how wrong an answer is. `RankingHinge` gives no loss once the right candidate is the nearest. If the right one is at 0.9 and two wrong ones at 0.5 and 0.7, the loss is 0.4 + 0.2: every wrong one that is too near counts. Two distances have to differ by at least a tiny `epsilon`, 0.001, to count as separated. Otherwise a model that says the same about everything would have no loss.
- **`course`** decides which examples are in which batch. `RoundsByLength` uses every example once per round.
- **`rules`** decide when to stop. The number of rounds always ends training as well.
- **`settings`** has the numbers, such as the learning rate.

## Run it

<!-- code: tests/usage/test_training.py:run -->
```python
training = small_training(rounds=300)
outcome = training.run()

assert outcome.reason == "nothing left to learn"
predictor = Predictor(model=training.model, vocabulary=training.vocabulary)
```

The model is trained in place, and on the graphics card if there is one. The vocabulary starts empty. Every value that training meets gets its own row in the table, as explained in [teach it something new](saving.md#teach-it-something-new).

## Ask it something

<!-- code: tests/usage/test_training.py:predict -->
```python
request = declare.request(entailment_request("a dog runs", "an animal runs", build=SegmentInput()))

assert predictor.predict(request).answer == ENTAILMENT
```

> **Features are optional, but they change the distances**
>
> A request without features works too, but the model then gets other vectors than in training, so the distances differ:

<!-- code: tests/usage/test_training.py:without-features -->
```python
bare = entailment_request("a dog runs", "an animal runs", build=SegmentInput())

assert predictor.predict(bare).distances != predictor.predict(declare.request(bare)).distances
```

## Score it

Compare the score with something simple. On these ten pairs, always giving the most common answer gets 40%.

<!-- code: tests/usage/test_training.py:score -->
```python
right = [answer for example in examples for answer in example.answers()]
given = [
    prediction.answer
    for prediction in predictor.predict_all([request for example in examples for request in example.requests()])
]
assert accuracy(given, right) == 100

always_the_same = MostCommonAnswer.learn(right)
assert accuracy(always_the_same.answer([("", "")] * len(right)), right) == 40
```

These are the pairs it was trained on. For a score that means something, use pairs it has never seen, as in [your own data](data.md).

## Stop earlier

The first rule that applies ends training, and the outcome says which one it was.

<!-- code: tests/usage/test_training.py:stop -->
```python
training = small_training(rounds=300)
training.rules = [NothingLeftToLearn(), MaxExamples(limit=20)]
outcome = training.run()

assert outcome.reason == "examples"
assert outcome.progress.examples == 20
```

## Break off and continue

With a checkpoint, everything is saved after every round. Start the same training again, and it goes on from there. Here it is cut off in the third round:

<!-- code: tests/usage/test_training.py:checkpoint -->
```python
class PowerCutError(Exception):
    """Something that breaks off training."""

def cut_in_round_three(number: int) -> None:
    if number == 3:
        raise PowerCutError

checkpoint = tmp_path / "small.ckpt"
with pytest.raises(PowerCutError):
    small_training(rounds=5).run(on_round=cut_in_round_three, checkpoint=checkpoint)

rounds: list[int] = []
small_training(rounds=5).run(on_round=rounds.append, checkpoint=checkpoint)
assert rounds == [3, 4, 5]
```

The third round is done again, and the result is the same as without the break.

Next: [save the model for later](saving.md).
