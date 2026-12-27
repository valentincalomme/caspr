---
id: MASSIVE
built: yes
code: src/caspr/data/massive.py
thesis: none
needed for: A, B, C
---
# MASSIVE

## Purpose
Reads MASSIVE, short requests to a voice assistant, in the ten languages of `docs/experiments.md`, section 4. Intents are the second task for RQ1 (Valentin, 26 December 2026). What else it offers is in `docs/datasets.md`.

## Promises
- **MASSIVE-1** A request has an intent, a scenario, a language, and a slot for every stretch that is marked, such as a date.
- **MASSIVE-2** The place of a slot is found in the request itself. In Chinese and Japanese the marked text has spaces that the request hasn't, and they are left out.
- **MASSIVE-3** All translations of a request are in the same split, in every language, and no request is in more than one split. With 60, 20 and 20 percent, stratified by intent, there are 9,965 for training, 3,275 for development and 3,281 for testing.
- **MASSIVE-4** Texts are in lower case, without spaces around them.
- **MASSIVE-5** A request whose marked text is another text is dropped with that reason. In version 1.1 there are none.

## Not included
- **The official splits.** Some test requests are also in training, such as 135 in Dutch (`docs/datasets.md`). So scores from other papers can't be compared directly with ours.
- Translation as a task. The translations are read, and only used to divide the requests. As labels, they would add the characters of all languages to what a hidden character is compared with.
- The judgments of the translators.

## Open questions
- **Slots in Chinese and Japanese.** Slots are asked about every word, and these languages have no spaces between words. A slot is then part of a longer "word", which gets the answer `slot:none`. Asking per character would solve that.
- Everything is in lower case, as for SICK. In German that hides which words are nouns.
- **How slots are scored.** 79% of the words are in no slot in the Dutch test part, so always answering `slot:none` scores 79% accuracy. A score over the slots alone, such as F1, would say more. The settings use accuracy, because that is what is built.
