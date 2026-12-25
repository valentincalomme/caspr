---
id: SOURCES
status: proposed
built: yes
code: src/caspr/data/sources.py
thesis: none
needed for: all
---
# Sources

## Purpose
Downloads the files we use, and makes sure that everyone has exactly the same ones. They are listed in `data/manifest.toml`.

## Promises
- **SOURCES-1** Every source has an address, a version, a SHA-256, a licence and what to cite. A missing or unknown field is an error.
- **SOURCES-2** A file with another checksum is an error, whether it was just downloaded or already there.
- **SOURCES-3** A file that is there and right is not downloaded again.
- **SOURCES-4** A download with the wrong checksum is not kept.
- **SOURCES-5** Raw files are never changed.

## Not included
- Caching of later steps. Reading SICK takes less than a second, so there is nothing to win yet.
- Data that needs an account.

## Open questions
- None.
