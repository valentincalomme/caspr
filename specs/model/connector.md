---
id: CONNECT
built: no
code: src/caspr/model/connector.py
thesis: 3.3.4 The Encoder
needed for: A, C
---
# Connector

## Purpose
Connects the features with the encoder and the reader, so that both can have their own size. Embeddings that were learned earlier can then be used in another model.

## Promises
- **CONNECT-1** Tokens are embedded and merged at the size of the features. One dense layer takes the result to the size of the model.
- **CONNECT-2** The tokens of the input and those of the task go through the same layer.
- **CONNECT-3** The layer is always there, also when both sizes are equal.
- **CONNECT-4** A projection has the size of the features. It is compared with the candidates as the merge gives them, and these go through no other layer.
- **CONNECT-5** Two tokens can be compared without the model: their distance depends on the features only.

## Not included
- Merging. Polarity changes the value half only, so the two halves can't be mixed before that.

## Open questions
- None.
