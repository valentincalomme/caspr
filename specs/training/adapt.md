---
id: ADAPT
built: yes
code: src/caspr/training/adapt.py
thesis: 3.5.4 Adding Something New
needed for: C
---
# Adding something new to a trained model

## Purpose
Takes a trained model and adds a label, a language or a task to it, in steps that each change more than the one before: only declare it, place it by averaging examples, train its tokens, train everything, or start from scratch. These are the five steps of experiment C.

## Promises

**Declaring (step 1)**
- **ADAPT-1** Something new can be declared and chosen without any example. No weight changes, and every earlier task gets the same distances as before.

**Placing (step 2)**
- **ADAPT-2** A new value is placed by the average of the projections of its examples. The value half of its vector, with all of its features, is then exactly that average. The key half belongs to all values of the key, so it stays as it is.
- **ADAPT-3** Placing trains nothing. It adds one row for every new answer in the examples, and one for what is unknown under its key if the key is new too. It leaves every weight that was there as it was, also the row for what is unknown.
- **ADAPT-4** An average close to -1 or 1 is cut off at 0.998, where the range of a new embedding ends too.
- **ADAPT-5** Placing without an example of something new is an error.

**Training (steps 3 to 5)**
- **ADAPT-6** Training only the tokens changes the rows of what is new, whether it was placed first or not, and of what is unknown. Everything else stays the same.
- **ADAPT-7** All steps fit in one settings file, as versions that start from the same model (CONFIG-26). Every version tests every task again, also those it doesn't train on (CONFIG-27).

## Not included
- Placing a new task. Its token is never an answer, so there are no projections of it to average. It can be declared and trained.
- Placing with `AddedMerge`, which can't be solved for one embedding. It is an error.
- What experiment C adds or holds out, how many examples it uses, and its other baselines, such as the place of a related language: issue 31.
- Mixing in old data. That is a number of training records for the old tasks.
- Correcting the attention of a model that is in use (`docs/research.md`, 3.8).

## Open questions
- **Is the average a good enough start?** There is no margin, so a projection only has to be nearest to the right answer, and can be far from it (`docs/implementation.md`, 8.13). Experiment C has to show it.
- **Is half a vector enough?** Only the value half can be placed without moving other values.
