"""Design check: can the model of the library produce text, one character at a time? Uses `caspr` as it is.

Two made-up tasks, learned together by one model:
  plural     made-up words, of which 60 are kept for the test. +s, or +es after an s, or y becomes ies
  translate  two words, each with one made-up translation. 100 combinations of 12 words, tested on the other 44
Usage: python produce.py <seed> <rounds>
"""
import random, sys, time
from functools import partial
import torch
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.items import Item, Origin
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import Segment, SegmentInput
from caspr.data.tasks import Produce, make_examples
from caspr.experiments.build import build_model
from caspr.experiments.first_prediction import FEATURES, MODEL
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training
from caspr.training.stopping import NothingLeftToLearn

LETTERS, SOURCE, TARGET = "abdegiklmnoprstuy", Token(segment="source"), Token(segment="target")
def plural(word): return word + "es" if word[-1] == "s" else word[:-1] + "ies" if word[-1] == "y" else word + "s"
def made_up(seed):
    rng = random.Random(seed); word = lambda: "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 5)))
    words = list(dict.fromkeys(word() for _ in range(1200)))[:460]; lexicon = {word(): word() for _ in range(12)}; pairs = [(a, b) for a in lexicon for b in lexicon]; rng.shuffle(pairs)
    item = lambda source, target: Item(origin=Origin(source="made up", item=source, line=0, language="en"), segments=(Segment(token=SOURCE, text=source), Segment(token=TARGET, text=target)))
    return {"plural": [item(w, plural(w)) for w in words], "translate": [item(f"{a} {b}", f"{lexicon[a]} {lexicon[b]}") for a, b in pairs]}
if __name__ == "__main__":
    seed, rounds = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(1); items = made_up(seed); held = {"plural": 60, "translate": 44}; start = time.time()
    tasks = {name: Produce(task=Token(task=name), source=SOURCE, target=TARGET, characters=tuple(Token(character=c) for c in LETTERS + " "), build=SegmentInput()) for name in items}
    examples = [one for name, task in tasks.items() for one in make_examples(task, items[name][held[name]:], seed="0")]
    vocabulary = Vocabulary(); model = build_model(FEATURES, MODEL, vocabulary, seed=seed)
    outcome = Training(model=model, examples=examples, vocabulary=vocabulary, objective=RankingHinge(), course=RoundsByLength([e.request.input.length for e in examples], batch_size=32, seed=seed), rules=[NothingLeftToLearn()], settings=FitSettings(rounds=rounds, seed=seed, learning_rate=2e-3, weight_decay=.05)).run()
    predictor = Predictor(model=model, vocabulary=vocabulary); answer = lambda requests: [one.answer for one in predictor.predict_all(requests)]
    print(f"seed {seed}: {len(examples)} examples, stopped for {outcome.reason} after {outcome.progress.steps} steps, {time.time() - start:.0f} s")
    for name, task in tasks.items():
        for which, some in (("learned", items[name][held[name]:][:40]), ("new", items[name][:held[name]])):
            texts = [[segment.text for segment in item.segments] for item in some]; written = task.write([a for a, _ in texts], answer=answer, at_most=20)
            print(f"  {name}, {which}: {sum(w == b for w, (_, b) in zip(written, texts))} of {len(texts)}. " + ", ".join(f"{a} > {w} ({b})" for w, (a, b) in list(zip(written, texts))[:4]))
