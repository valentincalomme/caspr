---
id: MEANINGS
built: yes
code: src/caspr/data/meanings.py
thesis: none
needed for: B
---
# Meanings of words

## Purpose
Reads what words mean. XL-WSD says which concept one word in a sentence stands for. WordNet says which of 26 kinds a noun names, such as an animal, a food or a time. Both are grounding tasks (Valentin, 27 December 2026).

## Promises
- **MEANINGS-1** In XL-WSD, the marks around a word are taken out of the sentence, and the concept is a label on that word.
- **MEANINGS-2** A noun has a kind only if it has one meaning in WordNet, in English or in Dutch.

## Not included
- **XL-WSD in Dutch and English.** The original stands on Google Drive, which this environment can't reach. What is read is a copy that others put on Hugging Face, of the test sets in German, French and Spanish. It has 862, 1,160 and 1,851 sentences.
- Smaller kinds, such as months or fruit (`docs/datasets.md`, section 3).

## Open questions
- **The candidates.** An answer is compared with all meanings in the data, about 400 to 900. Section 4.2.2 wants only the concepts that this word can refer to. That needs candidates that differ per record, and a task can't have those yet.
- **The licence** of XL-WSD. The copy says Apache 2.0, and the page of the original could not be read.
