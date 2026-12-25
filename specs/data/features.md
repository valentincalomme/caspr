---
id: FEATURES
status: proposed
built: yes
code: src/caspr/data/features.py
thesis: 3.1.4 Where Features Come From
needed for: A, C, D
---
# Where features come from

## Purpose
Looks up what is known about a token, and declares it on every token of a request. The versions that experiment A compares only differ in the source that is passed in.

## Promises

**Sources**
- **FEATURES-1** Features are read from a TOML file, so a new token, role, key or value needs no change to the code.
- **FEATURES-2** A file with an unknown field, a role that is missing, or a token that points to itself is an error.
- **FEATURES-3** Without features, a request stays exactly as it was.
- **FEATURES-4** Shuffled features give every token the features of another token with the same key, and no two tokens get those of the same one.
- **FEATURES-5** The same seed always gives the same shuffle, whatever the order in the file.
- **FEATURES-6** Shuffling is an error for a key with one token only, because there is nothing to swap with.

**Declaring them on a request**
- **FEATURES-7** The input, the task and the candidates all get their features, next to those that were already there.
- **FEATURES-8** Features of features are declared up to the given number of levels, so tokens that point to each other are no problem.
- **FEATURES-9** No token of the input has a feature, at any level, with the same key as a candidate.
- **FEATURES-10** Roles that a task asks about can be hidden, in the input, the task and the candidates, at every level.
- **FEATURES-11** The answer of an example stays the right one.

## Not included
- Which features characters and languages get. That is Valentin's choice, and only a file.
- Features of words. A word is a span that has to be found in the text first (issue 25).
- Features computed from the training data.

## Open questions
- FEATURES-9 hides the whole key and not only the right answer, because what is missing would give the answer away. Is that too strict anywhere? In a task that produces characters, no character could say that it is the capital of another one.
- Shuffling can give a token features that are equal to its own, if two tokens are described in the same way. How often that happens has to be counted before experiment A.
