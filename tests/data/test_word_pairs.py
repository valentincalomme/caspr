"""Tests of the tasks about two words."""

from collections.abc import Sequence

import pytest

from caspr.core.requests import Example
from caspr.core.tokens import Feature, Token
from caspr.data.features import Declare, DeclaredFeatures
from caspr.data.few_words import few_words
from caspr.data.segments import SegmentInput
from caspr.data.tasks import YES
from caspr.data.word_pairs import (
    FIRST,
    KIND_OF,
    SAME_KIND,
    TRANSLATION,
    Lexicon,
    Link,
    PairExamples,
    PairMaker,
    Relation,
    Word,
)

LEXICON = few_words()
WORDS = {word.text: word for word in LEXICON.words}
every_relation = pytest.mark.parametrize("relation", [TRANSLATION, SAME_KIND, KIND_OF])


def one_split(_: str) -> str:
    """Keep everything together."""
    return "train"


def ask(relation: Relation, *, others: int = 1000, seed: int = 0) -> PairExamples:
    """All examples of a relation in one split."""
    maker = PairMaker(build=SegmentInput(), split_of=one_split, others_per_yes=others, seed=seed)
    return maker.examples(LEXICON, relation)


def texts(example: Example) -> tuple[str, str]:
    """Read the two words back from the input."""
    tokens = example.request.input.tokens
    whole = "".join(placed.token.value for placed in tokens if placed.token.key == "character")
    border = next(placed.end for placed in tokens if placed.token == FIRST)
    return whole[:border], whole[border:]


def answers(examples: Sequence[Example]) -> dict[tuple[str, str], bool]:
    """The answer for every pair."""
    return {texts(example): example.answer == YES for example in examples}


@pytest.mark.spec("WORD_PAIRS-1")
@pytest.mark.parametrize(
    ("first", "second", "link"),
    [
        ("dog", "hond", "same"),
        ("dog", "mammal", "broader"),
        ("hond", "animal", "broader"),
        ("animal", "dog", "narrower"),
        ("dog", "kat", "sibling"),
        ("dog", "eagle", "distant"),
        ("dog", "bird", "distant"),
        ("dog", "Monday", "none"),
    ],
)
def test_links_follow_from_concepts(first: str, second: str, link: Link) -> None:
    """Whatever the language of the words."""
    assert LEXICON.link(WORDS[first], WORDS[second]) == link


@pytest.mark.spec("WORD_PAIRS-1")
def test_concepts_in_a_circle_are_no_problem() -> None:
    """Resources contain mistakes, and looking up what is broader must still end."""
    words = [Word(text=name, language="english", concept=name) for name in "ab"]
    lexicon = Lexicon(words=words, broader={"a": ("b",), "b": ("a",)})
    assert lexicon.link(*words) == "broader"


@pytest.mark.spec("WORD_PAIRS-2")
def test_a_text_has_one_meaning() -> None:
    """The input doesn't say in which language a word is, so this holds across languages."""
    words = [
        Word(text="kind", language="english", concept="sort"),
        Word(text="kind", language="dutch", concept="child"),
    ]
    with pytest.raises(ValueError, match="'kind' means both 'sort' and 'child'"):
        Lexicon(words=words, broader={})


@pytest.mark.spec("WORD_PAIRS-3")
def test_a_new_relation_is_only_data() -> None:
    """Being the opposite of "is a" was never thought of in the code."""
    relation = Relation(
        task=Token(task="includes"),
        yes=frozenset({"narrower"}),
        hard=frozenset({"broader"}),
        given_away_by=frozenset(),
    )
    includes, kind_of = answers(ask(relation).splits["train"]), answers(ask(KIND_OF).splits["train"])
    assert includes == {(second, first): answer for (first, second), answer in kind_of.items()}


@pytest.mark.spec("WORD_PAIRS-4")
def test_every_yes_is_there() -> None:
    """Counted by hand on nine concepts in two languages."""
    translation, same_kind, kind_of = (
        {pair for pair, yes in answers(ask(relation, others=0).splits["train"]).items() if yes}
        for relation in (TRANSLATION, SAME_KIND, KIND_OF)
    )
    assert len(translation) == 9 * 2
    assert {("dog", "hond"), ("hond", "dog")} <= translation
    # three pairs of siblings with two words each, in both orders, and the translations
    assert len(same_kind) == 3 * 4 * 2 + 9 * 2
    assert {("Monday", "vrijdag"), ("vrijdag", "Monday"), ("Monday", "maandag")} <= same_kind
    # seven direct links and three from an animal to "animal" through its class, between two words each
    assert len(kind_of) == (7 + 3) * 4
    assert ("dog", "dier") in kind_of


@pytest.mark.spec("WORD_PAIRS-5")
def test_every_hard_negative_is_there() -> None:
    """Also without any other negatives, so the answer can't be guessed from the topic."""
    kind_of = answers(ask(KIND_OF, others=0).splits["train"])
    assert all(kind_of[second, first] is not yes for (first, second), yes in kind_of.items())
    translation = answers(ask(TRANSLATION, others=0).splits["train"])
    assert translation["maandag", "Friday"] is False
    assert ("maandag", "vrijdag") not in translation
    same_kind = answers(ask(SAME_KIND, others=0).splits["train"])
    assert same_kind["dog", "animal"] is same_kind["animal", "dog"] is False


@every_relation
@pytest.mark.spec("WORD_PAIRS-6")
def test_the_number_of_other_negatives_is_given(relation: Relation) -> None:
    """The same seed gives the same ones, another seed others."""
    without, one, again, other = (
        answers(ask(relation, others=others, seed=seed).splits["train"])
        for others, seed in ((0, 0), (1, 0), (1, 0), (1, 1))
    )
    assert len(one) - len(without) == sum(without.values())
    assert one == again
    assert one.keys() != other.keys()
    added = [pair for pair in one if pair not in without]
    assert not any(one[pair] for pair in added)


@pytest.mark.spec("WORD_PAIRS-7")
def test_unclear_pairs_are_left_out() -> None:
    """Are a dog and an eagle the same kind of thing? Both are animals. So nobody is asked."""
    assert ("dog", "eagle") not in answers(ask(SAME_KIND).splits["train"])
    assert answers(ask(KIND_OF).splits["train"])["dog", "eagle"] is False


@pytest.mark.spec("WORD_PAIRS-14")
def test_a_long_list_can_be_limited() -> None:
    """Ten yes answers, as many hard noes, and one other for every yes."""
    maker = PairMaker(build=SegmentInput(), split_of=one_split, others_per_yes=1, seed=0, at_most=10)
    limited, everything = (
        answers(maker.examples(LEXICON, KIND_OF).splits["train"]),
        answers(ask(KIND_OF).splits["train"]),
    )
    assert limited.items() <= everything.items()
    assert (sum(limited.values()), len(limited)) == (10, 30)


@pytest.mark.spec("WORD_PAIRS-1")
def test_related_words_are_found_without_looking_at_all() -> None:
    """The same as comparing a word with every other one."""
    for first in LEXICON.words:
        links = {second: LEXICON.link(first, second) for second in LEXICON.words if second != first}
        expected = {second: link for second, link in links.items() if link not in {"distant", "none"}}
        assert dict(LEXICON.related(first)) == expected


@every_relation
@pytest.mark.spec("WORD_PAIRS-8")
def test_what_gives_the_answer_away_can_be_hidden(relation: Relation) -> None:
    """A fact is given to the model or asked of it, never both. Thesis: 3.1.4."""
    told = tuple(Feature(role=role, token=Token(concept="mammal")) for role in relation.given_away_by)
    source = DeclaredFeatures({FIRST: told})
    example = ask(relation).splits["train"][0]
    given, hidden = (
        Declare(source=source, levels=1, hidden_roles=roles).example(example)
        for roles in (frozenset[Token](), relation.given_away_by)
    )
    assert told
    assert given != example
    assert hidden == example


def dog_and_friday_apart(concept: str) -> str:
    """Test on one animal, one day and one broad word. Their neighbours are in training."""
    return "test" if concept in {"dog", "friday", "bird"} else "train"


def ask_apart(relation: Relation, *, others: int = 1000) -> PairExamples:
    """All examples of a relation, in two splits."""
    maker = PairMaker(build=SegmentInput(), split_of=dog_and_friday_apart, others_per_yes=others, seed=0)
    return maker.examples(LEXICON, relation)


@every_relation
@pytest.mark.spec("WORD_PAIRS-10")
def test_every_pair_is_asked_or_counted(relation: Relation) -> None:
    """A dog and a cat belong to test and training, so that pair is in neither."""
    apart, together = ask_apart(relation, others=0), ask(relation, others=0)
    pairs = [pair for kept in apart.splits.values() for pair in answers(kept)]
    assert not {("dog", "kat"), ("kat", "dog")} & set(pairs)
    assert len(pairs) + apart.left_out.total() == len(together.splits["train"])


@every_relation
@pytest.mark.spec("WORD_PAIRS-11", "WORD_PAIRS-12")
def test_training_examples_do_not_return(relation: Relation) -> None:
    """Compared by concept, so turning a pair around or translating it doesn't make it new."""
    concepts = {
        split: {frozenset(WORDS[text].concept for text in pair) for pair in answers(kept)}
        for split, kept in ask_apart(relation).splits.items()
    }
    assert concepts["train"].isdisjoint(concepts["test"])
    in_both = set[str]().union(*concepts["train"]) & set[str]().union(*concepts["test"])
    assert in_both <= {"animal", "mammal", "bird", "day"}
    assert "animal" in in_both


@pytest.mark.spec("WORD_PAIRS-13")
def test_the_narrower_word_decides() -> None:
    """Dogs are new and animals are not. No question about what is a kind of what gets lost."""
    apart = {split: answers(kept) for split, kept in ask_apart(KIND_OF).splits.items()}
    assert apart["test"]["dog", "animal"] is True
    assert apart["test"]["animal", "dog"] is False
    assert apart["train"]["cat", "animal"] is True
    assert sum(sum(kept.values()) for kept in apart.values()) == sum(answers(ask(KIND_OF).splits["train"]).values())
