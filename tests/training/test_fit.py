"""Tests of training, on ten made-up pairs and a tiny model."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Example, Input, PlacedToken
from caspr.core.tokens import Token
from caspr.core.vocabulary import Symbol, Vocabulary, unknown_symbol
from caspr.data.mix import MixedTasks
from caspr.data.rounds import RoundsByLength
from caspr.data.samplers import AdaptiveSampler, Rounds, TaskExamples
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.embedder import TokenEmbedder
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import SymbolTable
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import Objective, RankingHinge
from caspr.training.fit import Course, FitSettings, OnRound, Outcome, Training, rate_at
from caspr.training.stopping import MaxExamples, NothingLeftToLearn, StopRule

EXAMPLES = ten_pairs(build=SegmentInput())
LENGTHS = [example.request.input.length for example in EXAMPLES]
VOCABULARY = Vocabulary.of(token for example in EXAMPLES for token in example.request.tokens())
HINGE = RankingHinge()


def tiny_model(*, dropout: float = 0.0, symbols: int = len(VOCABULARY)) -> CasprModel:
    """Always the same weights at the start."""
    torch.manual_seed(0)
    return CasprModel(
        merge=GatedMerge(symbols=symbols, size=64, gates=LearnedGates(size=64)),
        connector=Connector(features=64, model=64),
        encoder=TransformerEncoder(size=64, layers=2, heads=4, dropout=dropout),
        reader=AttentionReader(size=64, layers=1, heads=4, dropout=dropout),
        projector=Projector(model=64, features=64),
    )


def train(  # noqa: PLR0913, everything that a test changes
    model: CasprModel,
    *rules: StopRule,
    rounds: int = 2,
    seed: int = 0,
    objective: Objective = HINGE,
    on_round: OnRound = lambda _: None,
    checkpoint: Path | None = None,
    course: Course | None = None,
) -> Outcome:
    """Train on the ten pairs, in batches of four."""
    return Training(
        model=model,
        examples=EXAMPLES,
        vocabulary=VOCABULARY,
        objective=objective,
        course=course or RoundsByLength(LENGTHS, batch_size=4, seed=seed),
        rules=rules,
        settings=FitSettings(rounds=rounds, seed=seed, learning_rate=1e-3, weight_decay=0.05),
    ).run(on_round=on_round, checkpoint=checkpoint)


def table_of(model: CasprModel) -> Tensor:
    """A copy of the embedding table."""
    [table] = [module for module in model.modules() if isinstance(module, SymbolTable)]
    return table.weight.detach().clone()


def training_on(
    examples: Sequence[Example],
    vocabulary: Vocabulary,
    *,
    model: CasprModel | None = None,
    rounds: int = 1,
    batch_size: int = 1,
) -> Training:
    """Without weight decay, so that a row of the table only changes if it is used."""
    return Training(
        model=model or tiny_model(symbols=len(vocabulary)),
        examples=examples,
        vocabulary=vocabulary,
        objective=RankingHinge(margin=1.0),
        course=RoundsByLength([example.request.input.length for example in examples], batch_size=batch_size, seed=0),
        rules=[],
        settings=FitSettings(rounds=rounds, seed=0, learning_rate=1e-3, weight_decay=0.0),
    )


def named(language: str) -> Example:
    """The first of the ten pairs, with a language as one more token on the text."""
    request = EXAMPLES[0].request
    language_token = PlacedToken(token=Token(language=language), start=0, end=request.input.length)
    placed = Input(tokens=(*request.input.tokens, language_token))
    return replace(EXAMPLES[0], request=replace(request, input=placed))


def vocabulary_with(*languages: str) -> Vocabulary:
    """Everything of the ten pairs, and these languages."""
    return Vocabulary.of(token for language in languages for token in named(language).request.tokens())


@pytest.mark.spec("FIT-16")
def test_something_new_gets_its_own_row_after_one_example() -> None:
    """Spanish starts from an unknown language that already learned from this example. After that it learns itself."""
    vocabulary = vocabulary_with("dutch", "french")
    dutch, spanish = Token(language="dutch"), Token(language="spanish")
    training = training_on([named("spanish")], vocabulary, rounds=3)
    start = table_of(training.model)
    as_unknown = TokenEmbedder(merge=training.model.merge, vocabulary=vocabulary)(spanish).detach()

    training.do_round()
    first = table_of(training.model)
    after = TokenEmbedder(merge=training.model.merge, vocabulary=vocabulary)(spanish)
    assert first[vocabulary.value(dutch)].equal(start[vocabulary.value(dutch)])
    assert vocabulary.value(spanish) == len(start) == len(first) - 1
    assert not after.equal(as_unknown)
    assert torch.cosine_similarity(after, as_unknown, dim=0) > 0.99

    training.do_round()
    second = table_of(training.model)
    assert len(second) == len(first)
    assert not second[vocabulary.value(spanish)].equal(first[vocabulary.value(spanish)])


@pytest.mark.spec("FIT-17")
def test_what_is_unknown_is_the_average_of_what_is_known() -> None:
    """Also of the languages that were added on the way. A key without any known value keeps the row it had."""
    vocabulary = vocabulary_with("dutch", "french")
    vocabulary.add([unknown_symbol("weather")])
    training = training_on([named("spanish")], vocabulary, rounds=2)
    rows = {symbol: number for number, symbol in enumerate(vocabulary)}
    start = table_of(training.model)
    training.run()
    table = table_of(training.model)
    known = [vocabulary.value(Token(language=name)) for name in ("dutch", "french", "spanish")]
    torch.testing.assert_close(table[rows[unknown_symbol("language")]], table[known].mean(dim=0))
    assert table[rows[unknown_symbol("weather")]].equal(start[rows[unknown_symbol("weather")]])


@pytest.mark.spec("FIT-16")
def test_a_model_can_start_without_any_symbol() -> None:
    """In the end everything in the examples has its own place, and all ten pairs are learned."""
    vocabulary = Vocabulary()
    model = tiny_model(symbols=len(vocabulary))
    training = training_on(EXAMPLES, vocabulary, model=model, rounds=300, batch_size=4)
    training.rules, training.objective = [NothingLeftToLearn()], HINGE
    assert training.run().reason == "nothing left to learn"
    assert set(vocabulary) == set(VOCABULARY)


@pytest.mark.spec("FIT-16")
def test_predicting_adds_nothing() -> None:
    """Only a training example is something to learn from."""
    vocabulary = vocabulary_with("dutch")
    model, size = tiny_model(symbols=len(vocabulary)), len(vocabulary)
    Predictor(model=model, vocabulary=vocabulary).predict(named("spanish").request)
    assert len(vocabulary) == len(table_of(model)) == size


@pytest.mark.spec("FIT-10", "FIT-16")
def test_going_on_after_something_was_added(tmp_path: Path) -> None:
    """The checkpoint knows what was added, so a fresh start with the small vocabulary ends with the same weights."""
    examples = [*EXAMPLES, named("spanish"), named("frisian")]

    def train_until(last: int, checkpoint: Path) -> tuple[list[Symbol], Tensor]:
        def stop(number: int) -> None:
            if number == last:
                raise BrokenOffError

        vocabulary = vocabulary_with("dutch")
        training = training_on(examples, vocabulary, rounds=5, batch_size=4)
        with suppress(BrokenOffError):
            training.run(on_round=stop, checkpoint=checkpoint)
        return list(vocabulary), weights(training.model)

    symbols, unbroken = train_until(6, tmp_path / "unbroken.ckpt")
    train_until(3, tmp_path / "broken.ckpt")
    symbols_after, broken = train_until(6, tmp_path / "broken.ckpt")
    assert symbols_after == symbols
    assert broken.equal(unbroken)


def two_tasks() -> Course:
    """The ten pairs as two tasks, of which the first has two examples that are only watched."""
    tasks = [TaskExamples(name="first", count=6, watched=2), TaskExamples(name="second", count=4)]
    rounds = Rounds(seed=0, steps=3, batch_size=4)
    sampler = AdaptiveSampler(tasks=tasks, rounds=rounds, minimum_share=0.3)
    return MixedTasks(tasks=tasks, lengths=LENGTHS, sampler=sampler, rounds=rounds)


def by_length() -> Course:
    """The ten pairs as one task."""
    return RoundsByLength(LENGTHS, batch_size=4, seed=0)


def weights(model: CasprModel) -> Tensor:
    """All weights in one row."""
    return torch.cat([parameter.detach().clone().flatten() for parameter in model.parameters()])


@dataclass
class ScriptedLoss:
    """Gives loss in training, and in the checks what the script says, one number per batch."""

    model: CasprModel
    script: list[float]
    checked: list[int] = field(default_factory=list)

    def __call__(self, distances: Tensor, answers: Tensor, /) -> Tensor:
        """Tell training and checking apart by the mode of the model."""
        if self.model.training:
            return HINGE(distances, answers) + 0.1 * distances.sum(dim=1)
        self.checked.append(len(answers))
        return torch.full((len(answers),), self.script.pop(0))


@pytest.mark.spec("FIT-1", "FIT-2")
def test_ten_pairs_are_learned_by_heart() -> None:
    """It stops well before the last round, and every answer is right."""
    model = tiny_model()
    outcome = train(model, NothingLeftToLearn(), rounds=300)
    assert outcome.reason == "nothing left to learn"
    assert not outcome.progress.loss_left
    predictions = Predictor(model=model, vocabulary=VOCABULARY).predict_all([e.request for e in EXAMPLES])
    assert [prediction.answer for prediction in predictions] == [example.answer for example in EXAMPLES]


@pytest.mark.spec("FIT-2", "FIT-7")
def test_the_last_round_ends_training_without_any_rule() -> None:
    """Ten pairs in batches of four are three steps per round."""
    outcome = train(tiny_model(), rounds=2)
    assert outcome.reason == "rounds"
    assert outcome.progress.steps == 6
    assert outcome.progress.examples == 20
    assert outcome.progress.characters == 2 * sum(example.request.input.length for example in EXAMPLES)
    assert 0 < outcome.progress.hours < 1


@pytest.mark.spec("FIT-4", "FIT-5")
def test_a_rule_stops_at_once_within_a_round() -> None:
    """The weights are those after the step that reached the limit, and not those of the end of the round."""
    after_step: list[Tensor] = []
    model = tiny_model()

    @dataclass
    class Watch:
        """Never stops, and keeps the weights after every step."""

        def check(self, _: object, /) -> None:
            after_step.append(weights(model))

    outcome = train(model, Watch(), MaxExamples(limit=1))
    assert outcome.progress.steps == 1
    assert len(after_step) == 1
    assert weights(model).equal(after_step[0])


@pytest.mark.spec("FIT-3")
def test_loss_is_checked_on_everything_and_without_dropout() -> None:
    """All batches are looked at before saying that nothing is left. One that gave loss is looked at first."""
    model = tiny_model(dropout=0.5)
    objective = ScriptedLoss(model=model, script=[0, 1, 0, 0, 0, 0])
    outcome = train(model, NothingLeftToLearn(), rounds=5, objective=objective)
    assert outcome.reason == "nothing left to learn"
    assert outcome.progress.steps == 6
    assert not objective.script
    assert sum(objective.checked[-3:]) == len(EXAMPLES)
    assert model.training


@pytest.mark.spec("FIT-6")
def test_the_same_seed_gives_the_same_weights() -> None:
    """Also with dropout. Another seed gives other weights, from the same start."""
    results = []
    for seed in (1, 1, 2):
        model = tiny_model(dropout=0.2)
        train(model, seed=seed)
        results.append(weights(model))
    assert results[0].equal(results[1])
    assert not results[0].equal(results[2])


def test_every_round_is_announced() -> None:
    """So that scores can be shown along the way."""
    seen: list[int] = []
    train(tiny_model(), rounds=3, on_round=seen.append)
    assert seen == [1, 2, 3]


@pytest.mark.spec("FIT-8")
def test_the_loss_of_a_batch_is_the_average_over_its_examples() -> None:
    """Adding a constant loss to every example adds no gradient, whatever the size of the batch."""

    def shifted(distances: Tensor, answers: Tensor) -> Tensor:
        return HINGE(distances, answers) + 1

    models: Sequence[CasprModel] = (tiny_model(), tiny_model())
    train(models[0])
    train(models[1], objective=shifted)
    assert weights(models[0]).equal(weights(models[1]))


@pytest.mark.spec("FIT-9")
def test_the_learning_rate_rises_and_falls() -> None:
    """Of 100 steps, ten go up. Halfway down it is half, and after the last step nothing is left."""
    assert [rate_at(step, steps=100) for step in (0, 4, 9, 10)] == pytest.approx([0.1, 0.5, 1, 1])
    assert [rate_at(step, steps=100) for step in (55, 100)] == pytest.approx([0.5, 0])


@pytest.mark.spec("FIT-9")
@pytest.mark.parametrize("steps", [1, 2, 10])
def test_very_short_training_has_a_learning_rate_too(steps: int) -> None:
    """No division by zero, and never a step without learning."""
    assert all(0 < rate_at(step, steps=steps) <= 1 for step in range(steps))


@dataclass
class ScriptedCourse:
    """Trains on the first two examples only, and writes down what it is asked and told."""

    steps: int = 1
    watched: Sequence[int] = (7, 3)
    planned: list[int] = field(default_factory=list)
    told: list[Sequence[str]] = field(default_factory=list)

    def plan(self, number: int, /) -> Sequence[Sequence[int]]:
        """One batch."""
        self.planned.append(number)
        return [[0, 1]]

    def everything(self) -> Sequence[Sequence[int]]:
        """The same batch."""
        return [[0, 1]]

    def observe(self, answers: Sequence[str], /) -> None:
        """Keep the answers."""
        self.told.append(answers)

    def state(self) -> dict[str, object]:
        """Nothing is remembered."""
        return {}

    def restore(self, state: Mapping[str, object], /) -> None:
        """Nothing is remembered."""


@pytest.mark.spec("FIT-12", "FIT-13")
def test_a_course_decides_and_sees_the_answers() -> None:
    """One plan per round, and after every round the answers on the watched examples, in their order."""
    course = ScriptedCourse()
    model = tiny_model(dropout=0.5)
    seen: list[list[str]] = []

    def answer(_: int) -> None:
        requests = [EXAMPLES[position].request for position in course.watched]
        given = Predictor(model=model, vocabulary=VOCABULARY).predict_all(requests)
        seen.append([str(prediction.answer) for prediction in given])

    outcome = train(model, rounds=3, course=course, on_round=answer)
    assert course.planned == [0, 1, 2]
    assert course.told == seen
    assert outcome.progress.examples == 6


class BrokenOffError(Exception):
    """Stands in for a laptop that is switched off."""


@pytest.mark.spec("FIT-10")
@pytest.mark.parametrize("make_course", [by_length, two_tasks])
@pytest.mark.parametrize("broken_off_after", [1, 3])
def test_going_on_gives_the_same_weights_as_not_stopping(
    tmp_path: Path, broken_off_after: int, make_course: Callable[[], Course]
) -> None:
    """With dropout, because that needs the right random numbers in every round. Also when a sampler has a memory."""

    def break_off(number: int) -> None:
        if number == broken_off_after:
            raise BrokenOffError

    unbroken, first, second = (tiny_model(dropout=0.2) for _ in range(3))
    expected = train(unbroken, rounds=5, course=make_course())
    checkpoint = tmp_path / "run.ckpt"
    with pytest.raises(BrokenOffError):
        train(first, rounds=5, checkpoint=checkpoint, on_round=break_off, course=make_course())
    seen: list[int] = []
    outcome = train(second, rounds=5, checkpoint=checkpoint, on_round=seen.append, course=make_course())
    assert seen == list(range(broken_off_after, 6))
    assert weights(second).equal(weights(unbroken))
    assert replace(outcome.progress, hours=0) == replace(expected.progress, hours=0)
    assert outcome.progress.hours > 0


@pytest.mark.spec("FIT-14")
def test_breaking_off_while_saving_keeps_the_round_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second time, only half of the file is written. Going on from the first still gives the same weights."""
    checkpoint = tmp_path / "run.ckpt"
    save = torch.save

    def save_half(state: dict[str, object], file: Path) -> None:
        save(state, file)
        if state["rounds"] == 2:
            file.write_bytes(file.read_bytes()[:1000])
            raise BrokenOffError

    unbroken, first, second = (tiny_model(dropout=0.2) for _ in range(3))
    train(unbroken, rounds=3)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", save_half)
        with pytest.raises(BrokenOffError):
            train(first, rounds=3, checkpoint=checkpoint)
    seen: list[int] = []
    train(second, rounds=3, checkpoint=checkpoint, on_round=seen.append)
    assert seen == [2, 3]
    assert weights(second).equal(weights(unbroken))


@pytest.mark.spec("FIT-11")
@pytest.mark.parametrize("rules", [[], [MaxExamples(limit=1)]])
def test_a_finished_run_does_not_go_on(tmp_path: Path, rules: list[StopRule]) -> None:
    """Whether it ended with the last round or for another reason."""
    first, second = tiny_model(), tiny_model()
    expected = train(first, *rules, checkpoint=tmp_path / "run.ckpt")
    assert train(second, *rules, checkpoint=tmp_path / "run.ckpt") == expected
    assert weights(second).equal(weights(first))


@pytest.mark.spec("FIT-19")
def test_a_checkpoint_can_be_written_less_often(tmp_path: Path) -> None:
    """After three rounds, the file is that of the second."""
    training = training_on(EXAMPLES, Vocabulary(VOCABULARY), rounds=3, batch_size=5)
    training.run(checkpoint=tmp_path / "run.ckpt", save_every=2)
    again = training_on(EXAMPLES, Vocabulary(VOCABULARY), batch_size=5)
    again.load(tmp_path / "run.ckpt")
    assert (training.rounds, again.rounds) == (3, 2)
