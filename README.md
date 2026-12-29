# CASPr

**Character-Attentive Structured Projections.** A Master's thesis about a small multilingual language model that is told what is already known, instead of having to learn it from data: explicitness over scale.

| Folder | What is in it |
|---|---|
| `docs/status.md` | Where we are, what comes next, and what is still open. **Start here** |
| `docs/research.md` | The claims, the design and every decision, by section of the paper |
| `docs/experiments.md` | Experiments, datasets and evidence per claim |
| `docs/by-heart.md` | For every task, dataset and language: whether 32 samples can be learned by heart |
| `docs/datasets.md` | Candidate datasets for more tasks and languages, to choose from |
| `docs/design-checks.md` | The results of the design checks, the basis for Appendix A |
| `docs/implementation.md` | What to build, when, and for which experiment |
| `docs/plan.md` | The milestones of the code. The work itself is in the issues on GitHub |
| `specs/` | What the main parts of the code promise, linked to its tests and to the thesis |
| `literature/` | All sources, and what they say that matters here |
| `paper/` | The text of the thesis, one file per section, with its figures |
| `experiments/` | One settings file per experiment |
| `design_checks/` | Small experiments on made-up data, one per design decision |
| `tutorial/` | How to use the library, step by step. The code in it comes from `tests/usage/` |
| `slides/` | The scripts behind the storyline deck and the figures |

## Commands

Everything runs from the top folder. `uv run --with ...` installs what a script needs on the fly. The code needs uv 0.14 or newer, for Python 3.15.3.

```
uv run python -m caspr.experiments.first_prediction              # learns ten made-up pairs, and predicts them
uv run python -m caspr.experiments.speed                          # which graphics card, and how fast
uv run python -m caspr.experiments.run experiments/sick.toml      # all runs of an experiment, then the table. Can be broken off and started again
uv run python -m caspr.experiments.table experiments/sick.toml    # only the table, from the recorded runs
uv run python -m caspr.experiments.by_heart experiments/by_heart.toml --only sick massive/nl    # can 32 samples be learned by heart? Without --only: every task, dataset and language
uv run mlflow ui --backend-store-uri sqlite:///runs/runs.db       # look at the recorded runs in a browser
CASPR_SICK=<path> CASPR_MASSIVE=<path> CASPR_HELPSTEER=data/raw CASPR_DATA=data just test    # also checks the real files, which are in data/raw after a run
uv run --with torch design_checks/groups.py                       # one design check
paper/build.sh 3-caspr                                            # a PDF of one section
```

### Working on the code

These commands are in the `justfile`, and the Git hooks and CI call the same ones. `just` lists them all.

```
just check         # style, types and tests, with coverage
just ci            # everything that CI runs
just fix           # format the code, and repair what can be repaired
just serve-docs    # the tutorial in a browser, at localhost:8000
just specs         # specs, and whether tests, code and thesis match them
just citations     # sources, figures and punctuation of the paper
```

This needs [just](https://just.systems) and [prek](https://prek.j178.dev). Install both with `uv tool install rust-just` and `uv tool install prek`, or with `mise install`, which takes the versions in `mise.toml`. Then `prek install --prepare-hooks` checks style and types before every commit.

## License

MIT, for everything in this repository: the code and the text of the thesis. See `LICENSE`.
