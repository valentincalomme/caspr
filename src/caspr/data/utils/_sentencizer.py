from collections.abc import Iterable

import spacy

nlp = spacy.load("xx_ent_wiki_sm")
nlp.add_pipe("sentencizer")


def get_sentences(text: str) -> Iterable[str]:
    """Splits text into sentences using spacy."""
    yield from (s.text.strip() for s in nlp(text).sents)
