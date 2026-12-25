# Development plan

What gets built, in which order. State as of 25 December 2026. A proposal until Valentin has reviewed it.

**The details are in the [issues on GitHub](https://github.com/valentincalomme/caspr/issues),** grouped by [milestone](https://github.com/valentincalomme/caspr/milestones). This page only has the order and the reasons. What a part promises is in its spec, see `specs/README.md`.

## Milestones

| | Milestone | Done when | Issues |
|---|---|---|---|
| 1 | First prediction | The model learns ten made-up pairs by heart, then answers one on "a dog runs" and "an animal runs" | 5 to 10 |
| 2 | Learns SICK | One full run on SICK, next to the reference scores. The pilot is deleted (done) | 11 to 14 |
| 3 | Runs we can repeat | A series of runs can stop, continue and become a table | 15 to 18 |
| 4 | Several tasks | SICK with and without word pairs is compared. Goal: clearly above 74.5% | 19 to 22 |
| 5 | Features (A, RQ1) | Our merge or R-GCN is chosen, and experiment A can run in full | 23 to 29 |
| 6 | Adapting and steering (C and D, RQ3 and RQ4) | Experiments C and D can run in full | 30 to 33 |
| 7 | Sharing and generation (B, RQ2) | Experiment B can run, plurals and short translations can be scored | 34 to 37 |
| 8 | Placeholders and showcases (E, S1, S3 to S5) | Each has its small run, or is dropped on purpose | 38 to 40 |

After milestone 6 there is a complete thesis with a smaller scope.

## Why this order

- It follows the stages in `docs/implementation.md`, section 1, and the order of experiments in `docs/experiments.md`, section 4.
- **Repeatable runs come before the first comparison,** so that every number in the thesis comes from a recorded run.
- **Several tasks come before features,** because word pairs are the first idea to get above 74.5%. The adaptive sampler is therefore built well before experiment B, which tests it.
- **Features are data.** The code of milestone 5 doesn't wait for the choice of features for characters.

## Labels

| Label | Meaning |
|---|---|
| `can start` | Needs no choice from Valentin before the work begins. Some mention a choice that comes up along the way |
| `needs input` | Valentin has to choose or approve something first. The issue says what |
| `approved` | Set by Valentin, after refining. Claude works on approved issues only |

The issues of milestone 1 are the exception: they are being built already, because Valentin asked for a first prediction.
