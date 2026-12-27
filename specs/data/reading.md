---
id: READING
built: yes
code: src/caspr/data/reading.py
thesis: none
needed for: B
---
# Questions about a paragraph

## Purpose
Reads SQuAD-NL (Dutch) and XQuAD (six languages): a question, and a paragraph in which the answer stands.

## Promises
- **READING-1** A record is a question and a paragraph. The answer is a label on a stretch of the paragraph, so the task is asked of every word: is it a part of the answer?
- **READING-2** The stretch covers whole words. If the answer starts or ends within a word, it is made longer.
- **READING-3** In XQuAD some answers stand one character off. The nearest place with the same text is taken. An answer that isn't in the paragraph drops the record.
- **READING-4** A question without an answer in SQuAD-NL has no label, and so `no` at every word.
- **READING-5** All translations of a question of XQuAD are in the same split. With 60, 20 and 20 percent there are 714, 238 and 238.

## Not included
- **The place itself as the answer**, as Valentin's document describes it (`At`). Asking every word gives the same information with the parts that exist.

## Open questions
- **Is asking every word the right form?** It costs one prediction per word, and nothing keeps the words of an answer together. The alternative, a place as the answer, needs vectors for places (`specs/data/records.md`).
- **SQuAD-NL and XQuAD share paragraphs**, because both come from SQuAD. One model that learns from both can see a test paragraph of one in the training part of the other.
- **The length.** The settings use at most 500 characters, as a proposal.
