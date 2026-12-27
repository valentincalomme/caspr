---
id: MEANINGS
built: yes
code: src/caspr/data/meanings.py
thesis: none
needed for: B
---
# Meanings of words

## Purpose
Reads what words mean. XL-WSD says which concept words in a sentence stand for. WordNet says which of 26 kinds a noun names, such as an animal, a food or a time. Both are grounding tasks (Valentin, 27 December 2026).

## Promises
- **MEANINGS-1** Dropped. It was about a copy of XL-WSD that marks words in the text, and the original is read now.
- **MEANINGS-2** A noun has a kind only if it has one meaning in WordNet, in English or in Dutch.
- **MEANINGS-3** In XL-WSD, the concept is a label on the word that stands for it, and a sentence can have several of them.
- **MEANINGS-4** A word for which XL-WSD gives several right concepts gets no label.

## Not included
- **The training sets of XL-WSD.** Outside English they are translated by a machine. Only the dev and test sets are read, in the seven languages that both XL-WSD and CASPr have. Dutch has 5,500 sentences, German 288 and French 295.
- Smaller kinds, such as months or fruit (`docs/datasets.md`, section 3).

## Open questions
- **The candidates.** An answer is compared with all meanings in the data, about 400 to 900. Section 4.2.2 wants only the concepts that this word can refer to. That needs candidates that differ per record, and a task can't have those yet.
- **Words with several right concepts.** Leaving them out costs 501 of 2,303 words in Spanish, 340 of 8,517 in English and under 3% elsewhere. The other option is to count each of them as right.
