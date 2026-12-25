"""A few English and Dutch words, to test word pairs with. Made up by hand, and not a dataset."""

from caspr.data.splits import Split
from caspr.data.word_pairs import Lexicon, Word

WORDS = {
    "animal": ("animal", "dier"),
    "mammal": ("mammal", "zoogdier"),
    "bird": ("bird", "vogel"),
    "dog": ("dog", "hond"),
    "cat": ("cat", "kat"),
    "eagle": ("eagle", "adelaar"),
    "day": ("day", "dag"),
    "monday": ("Monday", "maandag"),
    "friday": ("Friday", "vrijdag"),
}
BROADER = {
    "mammal": ("animal",),
    "bird": ("animal",),
    "dog": ("mammal",),
    "cat": ("mammal",),
    "eagle": ("bird",),
    "monday": ("day",),
    "friday": ("day",),
}

SPLITS: dict[str, Split] = {"cat": "dev", "monday": "dev", "eagle": "test", "friday": "test"}


def split_of(concept: str) -> Split:
    """Keep two concepts for development and two for testing."""
    return SPLITS.get(concept, "train")


def few_words() -> Lexicon:
    """Return nine concepts in two languages."""
    words = [
        Word(text=text, language=language, concept=concept)
        for concept, texts in WORDS.items()
        for language, text in zip(("english", "dutch"), texts, strict=True)
    ]
    return Lexicon(words=words, broader=BROADER)
