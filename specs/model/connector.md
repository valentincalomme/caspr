---
id: CONNECT
built: yes
code: src/caspr/model/connector.py
thesis: 3.3.4 The Encoder
needed for: A, C
---
# Connector and projector

## Purpose
Connects the features with the encoder and the reader, so that both can have their own size. Embeddings that were learned earlier can then be used in another model. The connector goes in, the projector comes back.

## Promises
- **CONNECT-1** Tokens are embedded and merged at the size of the features. One dense layer takes the result to the size of the model.
- **CONNECT-2** The tokens of the input and those of the task go through the same layer.
- **CONNECT-3** Both layers are always there, also when both sizes are equal.
- **CONNECT-4** A projection has the size of the features. It is compared with the candidates as the merge gives them, and these go through no other layer.
- **CONNECT-5** Every number of a projection lies between -1 and 1, like those of the candidates, by a tanh at the end.
- **CONNECT-6** The tanh can be left out, to compare. It then changes nothing else.

## Not included
- Merging. Polarity changes the value half only, so the two halves can't be mixed before that.

## Open questions
- **Can an averaged projection be the start of a new embedding?** The limit makes it possible to undo the tanh. But there is no margin, so a projection can lie far from its own target. See `docs/implementation.md`, 8.13.
