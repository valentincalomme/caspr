---
id: REQUEST
built: yes
code: src/caspr/core/requests.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Inputs, requests and examples

## Purpose
Says what the model gets: an input, a task placed on it, and the candidates. An example is one input with everything that is asked about it and the right answers, and can be written as comparisons between distances.

## Promises
- **REQUEST-1** A placed token has a start of 0 or more, and an end after its start.
- **REQUEST-2** An input has at least one token on a segment. A segment is as long as its furthest end, and the input as long as all segments together.
- **REQUEST-3** A request has at least two candidates, all different.
- **REQUEST-4** A task may be placed beyond the end of the input, as text that has to be produced will need.
- **REQUEST-5** Every answer that is named is one of the candidates, and named once. A rank has two candidates, the low and the high end.
- **REQUEST-6** A request can list every token it uses, so that a vocabulary can be made from it.
- **REQUEST-7** Every segment has positions of its own. A token without a segment is about the whole input.
- **REQUEST-8** A ranked answer says that the right candidate is nearer than all others, and every group that comes next nearer than all later groups. Candidates in one group are not compared.
- **REQUEST-9** Two ranks of the same task say that the higher one is nearer to the high end, and the lower one nearer to the low end. Equal ranks, and ranks of different tasks, say nothing.
- **REQUEST-10** One input can have many targets.
- **REQUEST-11** A target can come with characters of a new text that are written already. They are not in the input, and only this target sees them.
- **REQUEST-12** A new text is a segment after the last one of the input. A request for one of its characters places the task there. What is written at that place can't be shown with it.

## Not included
- How a text becomes an input: `specs/data/segments.md`.
- In which order the characters of a new text are asked for: `specs/model/producer.md`.
- A key that traces an example to its source.

## Open questions
- None.
