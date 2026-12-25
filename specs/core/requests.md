---
id: REQUEST
status: proposed
built: yes
code: src/caspr/core/requests.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Inputs, requests and examples

## Purpose
Says what the model gets: an input, a task placed on it, and the candidates. An example is a request with its right answer.

## Promises
- **REQUEST-1** A placed token has a start of 0 or more, and an end after its start.
- **REQUEST-2** An input has at least one token, and is as long as its furthest end.
- **REQUEST-3** A request has at least two candidates, all different.
- **REQUEST-4** A task may be placed beyond the end of the input, as text that has to be produced will need.
- **REQUEST-5** The answer of an example is one of its candidates.
- **REQUEST-6** A request can list every token it uses, so that a vocabulary can be made from it.

## Not included
- How a text becomes an input: `specs/data/segments.md`.
- A key that traces an example to its source. That comes with the first real dataset.
- Orderings in tiers (3.5.3), which the thesis doesn't test.

## Open questions
- None.
