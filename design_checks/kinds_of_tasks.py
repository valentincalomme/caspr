"""Design check: can one model learn all kinds of tasks at once? Uses `caspr` as it is.

Made-up English sentences: the/a/one + kind of size + animal + verb + place. One task has labels (does it eat or not is
said by the verb, so the label is the kind of verb), the others are self-supervised. All share the same split.
Usage: python kinds_of_tasks.py <seed> <rounds> <sentences> [fixed]
fixed: the self-supervised examples of the first round in every round
"""
import random, sys, time
from dataclasses import replace
from pathlib import Path
import torch
from pydantic import TypeAdapter
from caspr.core.tokens import Token
from caspr.data.items import Item, Label, Origin, divide
from caspr.data.segments import Segment
from caspr.data.self_supervised import CHANGES
from caspr.data.splits import SplitPlan
from caspr.experiments.settings import DataSettings, EverythingSettings, OneTask, TaskSettings, read_experiment
from caspr.experiments.train import prepare, train

WORDS = [["the", "a", "one", "every"], ["small", "big", "old", "young"], ["dog", "cat", "horse", "bird", "mouse"], ["sleeps", "runs", "eats", "waits", "sings", "jumps"], ["in the garden", "near the house", "on a hill", "under the bridge", "at night"]]
KIND = {"sleeps": "rest", "waits": "rest", "runs": "move", "jumps": "move", "eats": "other", "sings": "other"}
def items(count):
    rng = random.Random(0); every = [[a, b, c, d, e] for a in WORDS[0] for b in WORDS[1] for c in WORDS[2] for d in WORDS[3] for e in WORDS[4]]
    return [Item(origin=Origin(source="made up", item=str(n), line=n, language="en"), segments=(Segment(token=Token(segment="text"), text=" ".join(words)),), labels=(Label(field="activity", value=Token(activity=KIND[words[3]])),)) for n, words in enumerate(rng.sample(every, count))]
if __name__ == "__main__":
    seed, rounds, count = map(int, sys.argv[1:4]); torch.set_num_threads(1); start = time.time()
    run = read_experiment(Path(__file__).parents[1] / "experiments" / "sick.toml").runs[0]
    one = lambda kind, **own: TypeAdapter(OneTask).validate_python({"kind": kind, "data": "made_up", "metric": "accuracy", **own})
    named = {"activity": one("label", field="activity"), **{change: one("changed or not", change=change) for change in CHANGES}, "hidden character": one("hidden character", share=.1), "missing space": one("missing space"), "same text": one("same text")}
    data = {"made_up": DataSettings(source="made up", language="en", split=SplitPlan(train=60, dev=10, test=30, seed=0))}
    model = replace(run.model, size=64, dropout=0.0, encoder=replace(run.model.encoder, layers=2), reader=replace(run.model.reader, layers=1))
    run = replace(run, seed=seed, features=replace(run.features, size=64), model=model, tasks=TaskSettings(sampler=EverythingSettings(kind="everything"), data=data, named=named), training=replace(run.training, rounds=rounds, learning_rate=2e-3, metrics=replace(run.training.metrics, every=rounds)))
    tasks = prepare(run, read=lambda settings: divide(items(count), settings.split))
    if "fixed" in sys.argv: tasks = {name: replace(task, in_round=None) for name, task in tasks.items()}
    trained = train(tasks, run, look=lambda *_: None)
    print(f"seed {seed}: stopped for {trained.outcome.reason} after {trained.outcome.progress.steps} steps, {time.time() - start:.0f} s")
    for name, task in tasks.items(): print(f"  {name:20} {len(task.splits['train']):5} examples, test {trained.score(task, 'test'):5.1f}, most common answer {task.references['most common answer']:5.1f}")
