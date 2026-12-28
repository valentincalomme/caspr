---
id: TASKS
built: yes
code: src/caspr/data/tasks.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Tasks and annotators

## Purpose
A task says what is asked, where, and what kind of answer it has. An annotator turns records into examples for one or more tasks. An example has the same form for every task: an input, task tokens placed on it, and per task the candidates and the right answer (`specs/core/requests.md`). So the model and training don't know which kind of task they get.

## Promises

**All tasks**
- **TASKS-1** Every task makes no, one or many examples of a record, all of the same type. One model can learn all kinds of tasks at once.
- **TASKS-2** Examples are only made from the records of one split.
- **TASKS-3** The same records and seed give the same examples.
- **TASKS-11** An annotator that varies gives other examples in every round of training, and always as many (Valentin, 26 December 2026). An example at one position is about the same record in every round. If nothing can be asked about that record in some round, the example of the first round returns. Development and test are made once, and are the same for every seed of the run.
- **TASKS-4** A task is asked of the whole input, of every segment, of every word, or only of the stretches that have a label. A place without a label is not asked about, unless the task says what the answer is there, such as `entity:none`.
- **TASKS-12** Every kind of answer becomes comparisons: a choice, a ranked choice, a text and a rank. On the examples of `docs/inputs-and-tasks.md` there are as many as that document counts.
- **TASKS-13** Tasks that are asked together share one input. A label with a rank and a choice for the same concept share their candidates.
- **TASKS-16** Candidates are listed by the task, or are all values that the data has. An answer that isn't one of them is an error.

**Answers that are texts**
- **TASKS-5** Dropped: a text was written one character at a time only, and what was written already was a segment of the input. That the text ends is still the last answer (TASKS-17). The rest moved to PRODUCER-6.
- **TASKS-17** A text that has to be written gives one example, in which every character is asked for by a target of its own, and so is the end. A producer says which places are asked for, and what each of them sees (`specs/model/producer.md`). An annotator with such a task and without a producer is an error.
- **TASKS-8** A text that is part of the input is hidden behind placeholders, all of it at once, and every character of it is asked for.
- **TASKS-14** A task can say what the text has to be like, such as in English. Its token has that as a feature with the role `expects`, and texts without that property are not used.

**What the model is told**
- **TASKS-15** Labels that are known, such as the language, become features of the segments that they are about. A task whose answer would be told, or given away, is an error.

**Moved**
- **TASKS-6** Dropped: moved to PREPARE-1.
- **TASKS-7** Dropped: moved to PREPARE-2.
- **TASKS-9** Dropped: moved to PREPARE-5.

## Not included
- Making labels from the text itself: `specs/data/prepare.md`.
- Which data a task gets: `specs/data/pipeline.md`.
- Taking words out of training texts, and templates: `specs/data/placeholders.md`.
- Writing a text with a trained model: `specs/model/producer.md`.

## Open questions
- **Which tasks are asked together?** An annotator can ask several at once, which reads the text once. In the settings every task still has an annotator of its own, because the sampler gives a share to each task. Asking them together would tie their shares.
- A word is a stretch of letters and numbers, or one other sign. That doesn't work for Chinese or Japanese, which have no spaces.
