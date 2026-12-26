---
id: ITEMS
built: yes
code: src/caspr/data/items.py
thesis: none
needed for: all
---
# Items

## Purpose
One form for what every source gives: a text, or several that belong together, with what is known about them. An item gets its split here, before any task sees it.

## Promises
- **ITEMS-1** An item has one or more segments of text, and any number of labels, also none. A label belongs to a field, such as `topic`, and is about all of the text or a part.
- **ITEMS-2** The split belongs to the item. Every task on the same data trains, develops and tests on the same items (Valentin, 26 December 2026).
- **ITEMS-3** An item can name other texts that it belongs with, such as its translation. They get the same split.
- **ITEMS-4** A task can use a number of items per split. A smaller number gives a part of what a larger one gives, for every task the same, and the other splits stay as they are. More than there are is an error.
- **ITEMS-5** What was dropped is counted with its reason.

## Not included
- Turning items into examples: `specs/data/tasks.md`.
- Word pairs. Their unit is a concept, and they keep their own split: `specs/data/word_pairs.md`.

## Open questions
- **The same text in two sources** can still get two different splits. Splitting all sources together would solve that. It matters as soon as a run has two sources.
- **To be changed (Valentin, 26 December 2026):** which training items are used depends on the seed of the split, so all seeds of a run learn from the same 100 items. Every seed has to get another part of the training set. Still open: may two parts overlap when there is enough data for separate ones?
