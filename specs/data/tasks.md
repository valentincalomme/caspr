---
id: TASKS
built: yes
code: src/caspr/data/tasks.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Tasks

## Purpose
Turns items into examples. An example has the same form for every task: an input, a task token placed on it, the candidates and the right one (`specs/core/requests.md`). So the model and training don't know which kind of task they get. The self-supervised tasks are in `src/caspr/data/self_supervised.py`. Which ones there are was chosen by Valentin on 26 December 2026.

## Promises

**All tasks**
- **TASKS-1** Every task makes no, one or many examples of an item, all of the same type. One model can learn all kinds of tasks at once.
- **TASKS-2** Examples are only made from the items of one split.
- **TASKS-3** The same items and seed give the same examples.
- **TASKS-11** A task that varies gives other examples in every round of training, and always as many (Valentin, 26 December 2026). An example at one position is about the same item in every round. Development and test are made once, and are the same for every seed of the run.

**Supervised**
- **TASKS-4** A label is asked about where it is: all of the text, or a part. An item without a label in the field gives no example.
- **TASKS-5** A text is produced one character at a time. Every example sees the right characters before it, and the last answer says that the text ends. A trained model sees its own characters instead.

**Self-supervised**
- **TASKS-6** Every text is used once per round, also if it occurs in several items.
- **TASKS-7** For every kind of change, about half of the texts are changed, and the model says whether this one was. The changes are: shuffled characters, shuffled words, characters shuffled within words, the text reversed, every word reversed, random characters, random words, a typo, and a dropped word. A text that a change leaves as it is, such as a single word, is not used.
- **TASKS-8** Hidden characters are replaced by a placeholder, a share of them per text and at least one. Each is asked for, and the others stay hidden.
- **TASKS-9** Without spaces, the model says for a character whether a space came after it. All places with a space are asked about, and as many without one, as far as there are.
- **TASKS-10** A text is split between two words, and the model says whether both halves are of one text. Half of the time, the second one is of another text.

## Not included
- Hiding a whole word. The answer is then a text, so it needs producing.
- A field that says which words have no label. Tagging needs that.

## Open questions
- **Two halves of one text or not (TASKS-10)** often has no right answer, because many halves also fit another text (Valentin, 26 December). It is built, and not used in an experiment. Drop it?
- Shuffled words can still be a right sentence, such as "a cat and a dog", and a dropped word can leave one. Those answers are then not fair.
- Producing text runs the whole model again for every character. For long texts that is slow.
