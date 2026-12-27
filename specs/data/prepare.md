---
id: PREPARE
built: yes
code: src/caspr/data/prepare.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Labels from the text itself

## Purpose
Steps that change a record and add a label that follows from the text, so that a task needs no labels in the data. An ordinary task then asks for that label. Which steps there are was chosen by Valentin on 26 December 2026. The order of segments comes from `docs/inputs-and-tasks.md`.

## Promises
- **PREPARE-1** A step about one text uses every text once, also if it occurs in several records. What is known about that text stays with it, and what is known about a pair doesn't.
- **PREPARE-2** For every kind of change, about half of the texts are changed, and the label says whether this one was. The changes are: shuffled characters, shuffled words, characters shuffled within words, the text reversed, every word reversed, random characters, random words, a typo, and a dropped word. A text that a change leaves as it is, such as a single word, is not used.
- **PREPARE-3** Hidden characters are a share of the characters of a text, and at least one.
- **PREPARE-4** A hidden word is a whole word of a text with at least two.
- **PREPARE-5** Without spaces, the label says for a character whether a space came after it. All places with a space are asked about, and as many without one, as far as there are.
- **PREPARE-6** Segments are put in a random order, with their ranks in the original one as labels.
- **PREPARE-7** A label about a stretch is removed when the characters move. Other labels stay.

## Not included
- Whether two halves belong to one text. Many random halves also fit another text, so there is often no right answer. It was built and removed again (Valentin, 26 December 2026).

## Open questions
- Shuffled words can still be a right sentence, such as "a cat and a dog", and a dropped word can leave one. Those answers are then not fair.
- Two halves of a text in the wrong order are also a pair of segments to put in order. No source with stories or paragraphs is chosen yet.
