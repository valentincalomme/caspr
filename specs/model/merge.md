---
id: MERGE
built: yes
code: src/caspr/model/merge.py
thesis: 3.2 From Features to One Vector
needed for: A, C, D
---
# Merge

## Purpose
Turns a token and what is declared about it into one vector. The same merge makes the vectors of the input, the task and the candidates.

## Promises

**The vector**
- **MERGE-1** With the numbers and gates of the table in 3.2.5, the result is that of the table: 0.72, 0.32, 0.60, 0.31.
- **MERGE-2** Every number of a vector lies between -1 and 1.
- **MERGE-3** A token without features gets exactly the vector that `specs/model/identity.md` gives it.
- **MERGE-4** The order in which features are declared makes no difference.
- **MERGE-13** A token that is equal to the combined value of its features, their average weighted by the gates, keeps the vector it has without them. That holds for the key half and the value half.
- **MERGE-14** Before the tanh, every number lies between the lowest and the highest of its sources: the token itself and the averages of its groups. More features don't make a vector longer.

**Polarity and weight**
- **MERGE-5** A polarity only touches the value half of a feature.
- **MERGE-6** The weight of a feature that is alone in its group has no effect.
- **MERGE-7** Weights compare features within a group only: changing them in one group leaves the average of another as it was.

**Gates**
- **MERGE-8** The gates of a group depend on the key of the token, the role and the key of the feature, and not on any value.
- **MERGE-9** Before training, all gates are equal.
- **MERGE-15** The token itself has gates too. They are computed like those of a group, with a role that stands for "itself", so they depend on its key only.
- **MERGE-16** Only the share of a gate in the sum of all gates of a token counts, separately for every number.

**Features of features**
- **MERGE-10** A feature is embedded in the same way as the token itself, so with its own features. The recursion ends at a token without features, which is its plain identity, and the result doesn't depend on what else is in the batch.
- **MERGE-12** Everything that is declared on a token counts, however deep it is.
- **MERGE-11** Two tokens that point to each other get a vector like any other.

## Not included
- How far features of features are declared, and what ends a loop. Only `specs/data/features.md` decides that, with FEATURES-8. A token holds its features, so it can't contain itself.
- Which features a token has: `specs/data/features.md`.
- R-GCN, the alternative that experiment A compares with. It comes as another class with the same `Merge` protocol.
- Feature dropout, which is future work.

## Open questions
- None.
