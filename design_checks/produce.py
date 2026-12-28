"""Design check: can the model of the library produce text, in each of the three ways? Uses `caspr` as it is.

Three made-up tasks, learned together by one model:
  plural     made-up words, of which 60 are kept for the test. +s, or +es after an s, or y becomes ies
  translate  two words, each with one made-up translation. 100 combinations of 12 words, tested on the other 44
  either     one word with two right translations, both in training. No new words, because they can't be known
Usage: python produce.py <seed> <rounds of training> <one at a time | all at once | in rounds> [layers of the reader]
"""
import random, sys, time
from dataclasses import replace
import torch
from caspr.core.vocabulary import Vocabulary
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.rounds import RoundsByLength
from caspr.data.tasks import Annotator, RenewedExamples, Task
from caspr.experiments.build import build_model
from caspr.experiments.first_prediction import FEATURES, MODEL
from caspr.model.predictor import Predictor
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, write
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training
from caspr.training.stopping import NothingLeftToLearn

LETTERS = "abdegiklmnoprstuy"
SPACES = {"character": tuple(LETTERS + " ")}
def plural(word): return word + "es" if word[-1] == "s" else word[:-1] + "ies" if word[-1] == "y" else word + "s"
def made_up(seed):
    rng = random.Random(seed); word = lambda: "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 5)))
    words = list(dict.fromkeys(word() for _ in range(1200)))[:460]; lexicon = {word(): word() for _ in range(12)}; pairs = [(a, b) for a in lexicon for b in lexicon]; rng.shuffle(pairs)
    item = lambda task, source, target: Record(origin=Origin(source="made up", position=0), segments=(Segment(name="source", text=source),), labels=(Label(task, Text(target)),))
    both = [(word(), word()) for _ in range(40)]; both = [(word(), pair) for pair in both]
    return {"either": [item("either", a, one) for a, pair in both for one in pair], "plural": [item("plural", w, plural(w)) for w in words], "translate": [item("translate", f"{a} {b}", f"{lexicon[a]} {lexicon[b]}") for a, b in pairs]}
if __name__ == "__main__":
    seed, rounds, way = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; layers = int(sys.argv[4]) if len(sys.argv) > 4 else 1; torch.set_num_threads(1); items = made_up(seed); held = {"either": 0, "plural": 60, "translate": 44}; start = time.time()
    tasks = {name: Task(concept=name, answer=Text) for name in items}
    producer = {"one at a time": OneAtATime(), "all at once": AllAtOnce(), "in rounds": InRounds()}[way]; annotators = {name: Annotator(tasks=(task,), producer=producer) for name, task in tasks.items()}
    made = [RenewedExamples(annotators[name], items[name][held[name]:], spaces=SPACES, seed="0") for name in tasks]; examples = [example for own in made for example in map(own.in_round(0), range(len(own)))]
    where = [(own, place) for own in range(len(made)) for place in range(len(made[own]))]
    def in_round(number): ways = [own.in_round(number) for own in made]; return lambda place: ways[where[place][0]](where[place][1])
    vocabulary = Vocabulary(); model = build_model(FEATURES, replace(MODEL, reader=replace(MODEL.reader, layers=layers)), vocabulary, seed=seed)
    outcome = Training(model=model, examples=examples, vocabulary=vocabulary, objective=RankingHinge(), course=RoundsByLength([e.input.length for e in examples], batch_size=8, seed=seed), in_round=in_round if producer.varies else None, rules=[NothingLeftToLearn()], settings=FitSettings(rounds=rounds, seed=seed, learning_rate=2e-3, weight_decay=.05)).run()
    predictor = Predictor(model=model, vocabulary=vocabulary)
    print(f"{way}, seed {seed}: {len(examples)} texts, stopped for {outcome.reason} after {outcome.progress.steps} steps, {time.time() - start:.0f} s")
    for name, task in tasks.items():
        for which, some in (("learned", items[name][held[name]:][:80 if name == "either" else 40]), ("new", items[name][:held[name]])):
            right = {}; [right.setdefault(item.segments[0].text, set()).add(item.labels[0].answer.value) for item in some]
            texts = [annotators[name].new_text(task, next(item for item in some if item.segments[0].text == source), spaces=SPACES) for source in right]
            for how in ([InRounds(rounds=n) for n in (1, 4, 10, 20)] if way == "in rounds" else [producer]) if texts else []:
                written = write(predictor, how, texts, at_most=20)
                print(f"  {name}, {which}{f', {how.rounds} rounds' if way == 'in rounds' else ''}: {sum(w in own for w, own in zip(written, right.values()))} of {len(right)}. " + ", ".join(f"{a} > {w} ({'/'.join(sorted(own))})" for w, (a, own) in list(zip(written, right.items()))[:3]))
