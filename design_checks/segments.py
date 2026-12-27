"""Design check: how does attention best tell segments apart? Uses `caspr` as it is, with its three settings.

Made-up texts of letters. One model per setting learns three tasks together, which each need to know what is where:
  inside      does "ab" stand inside one segment? In half of the texts without, it runs over from one to the next
  same place  do two segments have the same letter at the third place?
  most a      ranks segments by how many times they have an a. Trained on 2 and 3 segments, also tested on 5
Usage: python segments.py <"running on" | numbered | related> <seed> <rounds> <texts per task> [<margin> <task> <task> ...]
Equal distances count as wrong in "most a". The share of them is printed, because they show a model that says the same
about every segment.
"""
import random, sys, time
from dataclasses import replace
import torch
from caspr.core.requests import Rank
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.records import At, Choice, Label, Origin, Record, Segment
from caspr.data.rounds import RoundsByLength
from caspr.data.tasks import Annotator, Task, make_examples
from caspr.evaluation.scores import pairs_in_order, right_answers
from caspr.experiments.build import build_model
from caspr.experiments.first_prediction import FEATURES, MODEL
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training

def record(texts, *labels): return Record(origin=Origin(source="made up", position=0), segments=tuple(Segment(name="text", text=text) for text in texts), labels=labels)
def text(rng, letters="abcdef", low=4, high=8): return "".join(rng.choice(letters) for _ in range(rng.randint(low, high)))
def inside(rng, _):
    yes = rng.random() < .5
    while True:
        texts = [text(rng) for _ in range(3)]
        if not yes and rng.random() < .5: at = rng.randrange(2); texts[at] = texts[at][:-1] + "a"; texts[at + 1] = "b" + texts[at + 1][1:]
        if any("ab" in one for one in texts) == yes: return record(texts, Label("inside", Choice("yes" if yes else "no")))
def same_place(rng, _):
    one, two = text(rng), text(rng); yes = rng.random() < .5
    third = one[2] if yes else rng.choice([letter for letter in "abcdef" if letter != one[2]])
    return record([one, two[:2] + third + two[3:]], Label("same_place", Choice("yes" if yes else "no")))
def most_a(rng, counts):
    while True:
        texts = [text(rng, "aabc") for _ in range(rng.choice(counts))]; ranks = [one.count("a") for one in texts]
        if len(set(ranks)) > 1: return record(texts, *(Label("most_a", Rank(rank), At(place)) for place, rank in enumerate(ranks)))
TASKS = {"inside": (inside, Task(concept="inside", answer=Choice, candidates=("yes", "no"), space="answer"), right_answers), "same place": (same_place, Task(concept="same_place", answer=Choice, candidates=("yes", "no"), space="answer"), right_answers), "most a": (most_a, Task(concept="most_a", answer=Rank, asked_of="segment", candidates=("few", "many")), pairs_in_order)}
MANY = Token(most_a="many")

if __name__ == "__main__":
    kind, (seed, rounds, count) = sys.argv[1], map(int, sys.argv[2:5]); torch.set_num_threads(1); start = time.time()
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0; chosen = sys.argv[6:] or list(TASKS)
    make = lambda name, number, some, counts: make_examples(Annotator(tasks=(TASKS[name][1],)), [TASKS[name][0](some, counts) for _ in range(number)], spaces={}, seed="0")
    examples = [one for name in chosen for one in make(name, count, random.Random(f"{name} {seed}"), (2, 3))]
    vocabulary = Vocabulary(); model = build_model(replace(FEATURES, size=64), replace(MODEL, size=64, segments=kind), vocabulary, seed=seed)
    outcome = Training(model=model, examples=examples, vocabulary=vocabulary, objective=RankingHinge(margin=margin), course=RoundsByLength([one.input.length for one in examples], batch_size=32, seed=seed), rules=[], settings=FitSettings(rounds=rounds, seed=seed, learning_rate=2e-3, weight_decay=.05)).run()
    predictor = Predictor(model=model, vocabulary=vocabulary); found = {}
    for name, counts in (*((name, (2, 3)) for name in chosen), *[("most a", (5,))] * ("most a" in chosen)):
        tests = make(name, 500, random.Random(f"test {name}"), counts)
        given = iter(predictor.predict_all([request for one in tests for request in one.requests()]))
        distances = [[next(given).distances for _ in one.targets] for one in tests]
        if name == "most a": pairs = [sorted(own, key=lambda one: one[MANY]) for own in distances]; found[f"equal, {counts[-1]}"] = 100 * sum(abs(a[MANY] - b[MANY]) < 1e-4 for own in pairs for a, b in zip(own, own[1:])) / sum(len(own) - 1 for own in pairs)
        found[name if counts != (5,) else "most a, 5 segments"] = TASKS[name][2](tests, distances)
    print(f"{kind:10} seed {seed}, {time.time() - start:4.0f} s, {outcome.reason}, margin {margin}: " + ", ".join(f"{name} {score:.1f}" for name, score in found.items()))
