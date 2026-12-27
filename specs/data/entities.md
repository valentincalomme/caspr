---
id: ENTITIES
built: yes
code: src/caspr/data/entities.py
thesis: none
needed for: B
---
# Entities

## Purpose
Reads MultiNERD: sentences in six of our languages, with names of 15 kinds, such as people, places, animals and diseases.

## Promises
- **ENTITIES-1** The text is made of the words of the dataset, with a space between them, and without one in Chinese.
- **ENTITIES-2** An entity is one label on the stretch from its first word to its last. Its kind has a readable name, such as `entity:celestial_body`.

## Not included
- **The training parts.** They are eight times as large as development and test together. Those are read and divided by our own rule, which gives 18,860 sentences or more for training in every language.
- The original spaces. The dataset doesn't have them, so a full stop has a space before it.

## Open questions
- **How entities are scored.** Most words are in no entity, so accuracy says little, as for the slots of MASSIVE. The settings use accuracy, because that is what is built.
