---
id: MODEL
built: yes
code: src/caspr/model/caspr.py
thesis: 3.5.1 The Nearest Candidate
needed for: all
---
# Model

## Purpose
Puts the merge, the connector, the encoder, the reader and the projector together, and compares the result with the candidates.

## Promises
- **MODEL-1** The same merge makes the vectors of the input, the task and the candidates.
- **MODEL-2** The result is one distance per candidate, and infinity for a candidate that was not asked for.
- **MODEL-5** A distance is divided by the square root of the size of a vector, so an epsilon means the same for a small and a large model.
- **MODEL-3** The parts are passed in, so any of them can be replaced by another with the same protocol.
- **MODEL-4** The candidates that share a batch with a request don't change its distances.
- **MODEL-6** Requests about the same input are read together, so the encoder reads that input once.
- **MODEL-7** Characters of a new text that are written already change the answers of the requests they come with, and no others. The encoder never gets them.

## Not included
- Learning: `specs/objective/hinge.md`.

## Open questions
- None.
