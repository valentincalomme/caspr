---
id: PRODUCER
built: yes
code: src/caspr/model/producer.py
thesis: 3.4.3 Producing Text
needed for: B
---
# Producing characters

## Purpose
Writes a text that is not in the input, such as a plural or a translation, in one of three ways. They share the model, the task and the candidates, which are all characters and one that marks the end. They only differ in what each character sees of the others, in training and in use.

| Way | Class | A character sees | Times the model is asked for a text of n characters |
|---|---|---|---|
| One at a time | `OneAtATime` | All before it | n + 1 |
| All at once | `AllAtOnce` | None | 1 |
| In rounds | `InRounds` | All that are not asked for in this round | The number of rounds |

## Promises

**All three**
- **PRODUCER-1** All three pass the same tests. Each can learn texts by heart and then write them, and one can be put in the place of another without changing anything else.
- **PRODUCER-2** The text is read once, whatever the way. The encoder never gets a character that was written. The task reads those next to what the encoder made of the text.
- **PRODUCER-3** No character sees the answer at its own place, in training or in use.
- **PRODUCER-4** A text stops before the first end, and is never longer than asked for.
- **PRODUCER-5** Many texts at once are the same as one by one.

**One at a time**
- **PRODUCER-6** In training, every character sees the right ones before it, and the last answer is the end. In use, it sees those that the model chose.

**All at once**
- **PRODUCER-7** No character sees another one. In training, a few places after the end are asked for as well, and the end is their answer too. In use, every place up to the longest text is asked for.

**In rounds**
- **PRODUCER-8** In training, a random number of places is asked for, at least one and at most all of them. They see the right characters at the others. Every round of training draws again, and development and test always have the same draw.
- **PRODUCER-9** In use, the first round is all at once, and its first end says how long the text can become. After that the least certain characters are asked for again, fewer in every round, and the others stay as they are.
- **PRODUCER-10** The certainty of a character is how much farther the second nearest candidate is than the nearest.

## Not included
- Whole documents: future work.
- Which way is best, and the scores of whole texts by length: issue 37. The accuracy in a run is that of single characters, each with the right ones that it may see. So it can't be compared between two ways.
- Keeping several half-written texts and choosing the best one later.
- Writing with `MixedReader`. It knows a place only by what is there, and at a new character there is nothing.

## Open questions
These are the questions 23 to 26 of `docs/inputs-and-tasks.md`, section 17, and two new ones. What is built is a proposal.
- **How many places are asked for?** Built: 3 after the end in training, as in design check 8.17. So the number of places doesn't give the length away.
- **What comes after the end?** Built: the end again. Such places could also be left out of the loss.
- **What keeps written characters apart from the text?** Built: they are on a segment of their own, after the last one, and count from 0. They are the same tokens as in the text. A generated text is a prediction and not an extra segment (Settled), so only the reader gets them.
- **What are all characters?** Built: every character in the labels of the training data.
- **Should written characters inform each other before the task reads them?** The encoder does that for the text. Built without, because it is simpler.
- **Is the gap between two distances a good certainty?** The loss only asks for the right order, so a large gap may mean little.
