---
id: INFERENCE
built: yes
code: src/caspr/data/inference.py
thesis: none
needed for: A, C
---
# Inference: XNLI and Breaking NLI

## Purpose
Reads two more datasets that ask whether one sentence follows from another, next to SICK. XNLI has the same pairs in seven languages, and Breaking NLI pairs that differ in one word (`docs/experiments.md`, section 4).

## Promises
- **INFERENCE-1** A pair has a premise, a hypothesis, and one of the same three answers as SICK: entailment, neutral or contradiction.
- **INFERENCE-2** All translations of a pair of XNLI are in the same split, in every language. With 60, 20 and 20 percent there are 4,500, 1,500 and 1,500.
- **INFERENCE-3** If a line of XNLI has different answers in two languages, the lines are not about the same pair, and that is an error.
- **INFERENCE-4** A pair of Breaking NLI also has a category, such as `colors`, so every category can be reported by itself.

## Not included
- **The training part of XNLI.** It is in English only (MultiNLI), and translated by a machine for the other languages.
- The official parts of XNLI. Development and test are read together and divided by our own rule.

## Open questions
- Whether SICK or MultiNLI is the main training set is still open (`docs/status.md`). If it is MultiNLI, its genres and sentences have to be checked against XNLI.
