---
id: RECORDS
built: yes
code: src/caspr/data/records.py
thesis: none
needed for: all
---
# Records

## Purpose
One form for what every source gives: a text, or several that belong together, with what is known about them. A record gets its split here, before any task sees it. The design is Valentin's, `docs/inputs-and-tasks.md`.

## Promises
- **RECORDS-1** A record has one or more segments of text, and any number of labels, also none. A label has a concept, such as `sentiment`, and an answer of one of three kinds: a choice, a text or a rank. A choice can say what comes second, third and so on.
- **RECORDS-2** The split belongs to the record. Every task on the same data trains, develops and tests on the same records (Valentin, 26 December 2026).
- **RECORDS-3** A record can name other texts that it belongs with, such as its translation. They get the same split.
- **RECORDS-4** A task can use a number of records per split. A smaller number gives a part of what a larger one gives, for every task the same, and the other splits stay as they are. More than there are is an error.
- **RECORDS-5** What was dropped is counted with its reason.
- **RECORDS-6** A label is about the whole record, a segment, or a stretch of one. A place that isn't in the text is an error.
- **RECORDS-7** Every seed of a run can train on other records (Valentin, 26 December 2026). Two parts have nothing in common if each has at most half of the records, and four if each has at most a quarter. Above that they overlap.
- **RECORDS-8** The words of a text are stretches of letters and digits, and every punctuation mark by itself. In Hindi and Arabic, vowel signs belong to the word. In Chinese and Japanese, which have no spaces between words, every character counts as a word. A placeholder counts as one word, whatever its length.

## Not included
- Turning records into examples: `specs/data/tasks.md`.
- Reading files: `specs/data/pipeline.md`.
- Word pairs. Their unit is a concept, and they keep their own split: `specs/data/word_pairs.md`.
- A place in the text as an answer, such as "where is the answer to this question?". The design mentions it, but not which vectors the places would have.

## Open questions
- **Is a character the right word in Chinese and Japanese?** Built this way so that slots, entities and answers can be asked there at all. The other option is a program that finds words, with its own mistakes and one more dependency.
- **The same text in two sources** can still get two different splits. Splitting all sources together would solve that. It matters as soon as a run has two sources.
- **The split is by percentage, with connected texts together.** The design proposed a hash of the text, which never changes when records are added, but can't keep a translation or a shared sentence together. Built as Valentin decided on 26 December 2026.
