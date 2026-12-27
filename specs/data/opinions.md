---
id: OPINIONS
built: yes
code: src/caspr/data/opinions.py
thesis: none
needed for: B
---
# Opinions: sentiment, irony and toxicity

## Purpose
Reads four datasets in which people judged a text: DBRD (reviews of books, Dutch), Tweet Sentiment Multilingual (six languages), MultiPICo (irony, seven of our languages) and TextDetox (toxicity, eight).

## Promises
- **OPINIONS-1** A review of DBRD is `positive` or `negative`. A tweet can also be `neutral`.
- **OPINIONS-2** The English tweets write some characters as a code, such as `\u2019`. The code is replaced by the character.
- **OPINIONS-3** In MultiPICo, a record is a post and a reply. The reply is ironic if most of the people who read it say so. Without a majority, the record is dropped with that reason.
- **OPINIONS-4** A message of TextDetox is toxic or not.

## Not included
- How many people chose each answer in MultiPICo, and who they are. The dataset was made to study that.
- The official parts. Everything is read and divided by our own rule.

## Open questions
- **What to do with disagreement on irony.** With a majority, 233 of 2,999 English replies have a tie and are dropped. The other option is to use the votes themselves.
- Toxic may mean something else per language in TextDetox, because its parts come from different sources (`docs/datasets.md`).
