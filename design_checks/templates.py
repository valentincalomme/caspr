"""Design check: does a model learn from templates what it then does with real words? Uses `caspr` as it is.

Made-up words of six kinds, 20 of each. In "the X sees the Y", the kind of X decides between three answers.
What a model can train on, in any combination:
  templates  "the [means concept:k1] sees the [means concept:k4]", 144 of them, with new lengths in every round
  lists      which kind is this word? Every word by itself
  filled     every template once per round, filled in with the first ten words of every kind
  inside     the same sentences as in filled, and which kind is every word in it? Never which answer they have
  copy       which kind is this placeholder? The type is visible, which the library doesn't allow, so it is turned off
With declared spans, every word says its kind as a placeholder does: "means concept:k1", in training and in the test.
The test: real sentences with the other ten words of every kind. Guessing gives 33%.
Usage: python templates.py <seed> <steps> <spans on words: no | bare | declared> <what to train on, such as templates+lists>
"""
import random, sys, time
from dataclasses import replace
import torch
import caspr.data.tasks as library
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.placeholders import Replaced, Substitute, Typed, Words, placeholders, template
from caspr.data.records import At, Choice, Label, Origin, Record, Segment
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SPAN
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.data.words import bare_spans
from caspr.experiments.build import build_model
from caspr.experiments.first_prediction import FEATURES, MODEL
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training

KINDS, LETTERS = 6, "abdegiklmnoprstuy"
FRAMES = ("the {} sees the {}", "a {} near a {}", "now {} and {}", "{} likes the {}")
SPACES = {"answer": ("0", "1", "2"), "concept": tuple(f"k{kind}" for kind in range(KINDS))}
ANSWER = Task(concept="answer", answer=Choice); KIND = Task(concept="concept", answer=Choice, asked_of="stretch")
token = lambda kind: SPAN.feature("means", concept=f"k{kind}")
def record(segment, labels): return Record(origin=Origin(source="made up", position=0), segments=(segment,), labels=tuple(labels))
def filled_in(one):  # with the kind of every placeholder as a label, which moves along
    kinds = [Label("concept", Choice(own.token.features[0].feature.token.value), At(0, own.start, own.end)) for own in one.segments[0].placeholders]
    return replace(one, labels=(*one.labels, *kinds))
if __name__ == "__main__":
    seed, steps, spans, parts = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4].split("+"); torch.set_num_threads(1); start = time.time()
    rng = random.Random(seed); made = set()
    while len(made) < KINDS * 20: made.add("".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 7))))
    made = sorted(made); rng.shuffle(made); words = {kind: made[kind * 20:][:20] for kind in range(KINDS)}
    seen, new = (Words({token(kind): own[part] for kind, own in words.items()}) for part in (slice(10), slice(10, 20)))
    templates = [filled_in(record(template(frame.format(f"[means concept:k{a}]", f"[means concept:k{b}]"), name="text"), [Label("answer", Choice(str(a % 3)))])) for frame in FRAMES for a in range(KINDS) for b in range(KINDS)]
    lists = [record(Segment(name="text", text=word), [Label("concept", Choice(f"k{kind}"), At(0, 0, len(word)))]) for kind, own in words.items() for word in own]
    length = Substitute(find=placeholders, put=Typed(words=Words({token(kind): own for kind, own in words.items()})), share=1); fill = Substitute(find=placeholders, put=Replaced(words=seen), share=1)
    all_parts = {"templates": (Annotator(tasks=(ANSWER,), prepare=length), templates), "lists": (Annotator(tasks=(KIND,)), lists), "filled": (Annotator(tasks=(ANSWER,), prepare=fill), templates), "inside": (Annotator(tasks=(KIND,), prepare=fill), templates), "copy": (Annotator(tasks=(KIND,), prepare=length), templates)}
    if "copy" in parts: library.hide = lambda token, keys: token
    kind_of = {word: token(kind) for kind, own in words.items() for word in own}
    def look(example):  # places the spans on words
        if spans == "no": return example
        text = example.input; found = {(p.segment, p.start): p.token.value for p in text.tokens if p.token.key == "character"}
        written = lambda p: "".join(found.get((p.segment, place), "") for place in range(p.start, p.end))
        return replace(example, input=replace(text, tokens=tuple(replace(p, token=kind_of[written(p)]) if spans == "declared" and p.token == SPAN and written(p) in kind_of else p for p in bare_spans()(text).tokens)))
    chosen = [RenewedExamples(annotator, records, spaces=SPACES, seed=f"{seed}, {name}") for name, (annotator, records) in all_parts.items() if name in parts]
    where = [(own, place) for own in range(len(chosen)) for place in range(len(chosen[own]))]
    def in_round(number): ways = [own.in_round(number) for own in chosen]; return lambda place: look(ways[where[place][0]](where[place][1]))
    examples = [in_round(0)(place) for place in range(len(where))]; course = RoundsByLength([e.input.length for e in examples], batch_size=16, seed=seed)
    vocabulary = Vocabulary(); model = build_model(FEATURES, MODEL, vocabulary, seed=seed)
    outcome = Training(model=model, examples=examples, vocabulary=vocabulary, objective=RankingHinge(), course=course, in_round=in_round, rules=[], settings=FitSettings(rounds=round(steps / course.steps), seed=seed, learning_rate=2e-3, weight_decay=.05)).run()
    predictor = Predictor(model=model, vocabulary=vocabulary)
    def score(annotator, records): some = [look(e) for e in make_examples(annotator, records, spaces=SPACES, seed="test")]; given = iter(predictor.predict_all([r for e in some for r in e.requests()])); right = [next(given).answer == a for e in some for a in e.answers()]; return 100 * sum(right) / len(right)
    ask = lambda put, task: score(Annotator(tasks=(task,), prepare=Substitute(find=placeholders, put=put, share=1)), templates * 3)
    print(f"{'+'.join(parts)}, spans {spans}, seed {seed}: real sentences with new words {ask(Replaced(words=new), ANSWER):.0f}, with the first ten {ask(Replaced(words=seen), ANSWER):.0f}, templates {ask(length.put, ANSWER):.0f}. Kind of a word by itself {score(Annotator(tasks=(KIND,)), lists):.0f}, of new words in a sentence {ask(Replaced(words=new), KIND):.0f}. {outcome.progress.steps} steps, {time.time() - start:.0f} s", flush=True)
