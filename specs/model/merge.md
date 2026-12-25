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
- **MERGE-1** With the numbers and gates of the table in 3.2.5, the result is that of the table: 0.50, 0.23, 0.81, 0.20.
- **MERGE-2** Every vector has length 1.
- **MERGE-3** A token without features gets exactly the vector that `specs/model/identity.md` gives it.
- **MERGE-4** The order in which features are declared makes no difference.

**Polarity and weight**
- **MERGE-5** A polarity only touches the value half of a feature.
- **MERGE-6** The weight of a feature that is alone in its group has no effect.
- **MERGE-7** Weights compare features within a group only: changing them in one group leaves the average of another as it was.

**Gates**
- **MERGE-8** The gates of a group depend on the key of the token, the role and the key of the feature, and not on any value.
- **MERGE-9** Before training, every gate is half open.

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
