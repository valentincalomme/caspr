from __future__ import annotations

from collections.abc import Collection
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, model_validator


class Token(BaseModel, frozen=True, strict=True, arbitrary_types_allowed=True):
    """Tokens are used to represent inputs, tasks, targets, and features."""

    key: Annotated[str, Field(min_length=1, max_length=255)]
    """Key representing the token's type. For instance `subword`."""

    value: Annotated[str, Field(min_length=1, max_length=255)]
    """The token's value. For instance, a word, a character, a digit, etc."""

    features: Annotated[
        Collection[Feature],
        BeforeValidator(lambda x: frozenset(_ for _ in x if _.weight != 0)),
    ] = Field(default_factory=frozenset)
    """Set of features attached to the token. Allowed to be empty.

    NOTE: Only features with non-zero weight are kept.
    """

    is_abstract: bool = False
    """Whether the token represents an abstract concept."""

    @property
    def length(self) -> Annotated[int, Field(ge=0)]:
        """Length of the token value. Abstract tokens have zero-length."""
        return len(self.value) * (not self.is_abstract)


class Feature(Token, frozen=True, strict=True, arbitrary_types_allowed=True):
    """A feature is an abstract token with a feature name and a weight."""

    name: Annotated[str, Field(min_length=1, max_length=255)] = ""
    """What the feature represents, e.g. `INPUT_LANGUAGE`.

    Setting a name is optional. If no name is passed, the token's key is used.

    If we are performing machine translation, and we would like to fine-tune on a
    particular language pair, it may be helpful to provide the task token with features
    representing the input and target languages. Since the language tokens would have
    the same keys, it is helpful there to provide them with a name to differentiate the
    input language from the target language.
    """

    weight: Annotated[float, Field(ge=0)] = 1.0
    """Weight attached to that particular feature. Cannot be negative.

    Setting the weight to 0.0 effectively "deletes" the feature as it will be ignored.

    Setting a weight for a feature may be helpful when wanting to express proportions.
    A classic example of this would be to provide a task token with the distribution
    of the target tokens. For instance, let's say that we want to perform a language
    detection task, and we know the probability of each language to come up, due to
    historical data. We could then provide the task token with the following features:

    - `Feature("TARGET", LANGUAGE_1_TOKEN, WEIGHT=LANGUAGE_1_PROBABILITY)`
    - `Feature("TARGET", LANGUAGE_2_TOKEN, WEIGHT=LANGUAGE_2_PROBABILITY)`
    - `Feature("TARGET", LANGUAGE_3_TOKEN, WEIGHT=LANGUAGE_3_PROBABILITY)`
    - and so on.

    We could then also provide the task with languages we do not expect to see at all
    if we notice that it improves performance. We could then add features like so:

    - `Feature("EXCLUDED_TARGET", LANGUAGE_4_TOKEN)`
    - `Feature("EXCLUDED_TARGET", LANGUAGE_5_TOKEN)`
    """

    is_abstract: bool = True
    """By default, a feature is abstract.

    It can be concrete, however, in scenarios like next token prediction, where the
    target itself is a concrete token.
    """

    @model_validator(mode="before")
    @classmethod
    def set_name_if_not_provided(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Return the key if no name is provided."""
        if data.get("name", "") == "":
            data["name"] = data.get("key")
        return data
