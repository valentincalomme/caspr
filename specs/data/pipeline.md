---
id: PIPELINE
built: yes
code: src/caspr/data/adapters.py
thesis: none
needed for: all
---
# From a source to examples

## Purpose
The way from a file or a feed to examples, in steps that can be exchanged: a source gives raw records, an adapter says what their fields mean, filters leave some out, and a chain puts a dataset and an annotator together. A sampler then mixes the chains (`specs/data/samplers.md`). Only the source knows a format, only the adapter knows a dataset, and only the annotator knows a task. The design is in `docs/inputs-and-tasks.md`.

## Promises

**Source**
- **PIPELINE-1** A source gives a number of raw records at a time, goes on where it stopped, and says when nothing will follow. If it has a length, every record can be looked up.
- **PIPELINE-2** A source without a length is read up to a number of records, or until it has nothing right now. Reading never waits.
- **PIPELINE-3** A table with commas or tabs, a file with a JSON object per line, and a parquet file give the same raw records.

**Adapter and filter**
- **PIPELINE-4** An adapter is data. It takes segments and labels from fields, computes them with a function, or gives every record the same label.
- **PIPELINE-5** A record with an empty text, without a label, or with a label that isn't in the list is dropped with that reason. A field that doesn't exist is an error, because then the adapter is wrong.
- **PIPELINE-6** A filter drops records, and the first one that does gives the reason.

**Chain**
- **PIPELINE-7** A label that a task needs and the adapter doesn't provide is an error before anything is read.
- **PIPELINE-8** Chains on the same dataset share its splits, and know its values, which are the candidates of a task that lists none. So another language is one more adapter, without a change to a task. A text that has to be written is compared with the characters of texts like it, such as all translations into French.

**All languages at once**
- **PIPELINE-9** Several datasets, such as one per language, can be read as one. Each keeps the splits that it has by itself, so tasks on one language and on all of them can be in one model. If that puts a text in two splits, the later record is dropped with that reason.

## Not included
- A database or a web feed as a source. They fit the same protocol, and come when an experiment needs one.
- Keeping what was read from a feed, so that a run can be repeated. It is a file of records, once there is a feed.

## Open questions
- Splits are divided once everything is read. A feed without an end would need a rule per record. That is the hash of the design, and only matters when there is such a feed.
