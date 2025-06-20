from __future__ import annotations

from functools import partial
from typing import Annotated, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from caspr.enums import TokenType
from caspr.errors import CasprError


class Token(BaseModel):
    """Tokens are used to represent inputs, tasks, targets, and features."""

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    def __hash__(self) -> int:
        return hash(self.model_dump_json())

    key: Annotated[str, Field(min_length=1, max_length=255)]
    """Key representing the token's type. For instance `span`.

    Keys are relevant to differentiate tokens that may have the same value but that may
    represent different concepts. For example, we might have two tokens with the value
    "english". One may represent the concept of the english language, and the other may
    represent a span of characters in a sentence. These two tokens should be allowed
    to be represented by different embeddings.

    In practice, the key will be used to point to a particular embedding table.
    """

    value: Annotated[str, Field(min_length=1, max_length=255)]
    """The token's value. For instance, a word, a character, a digit, etc.

    In practice, the value will be used to point to a particular embedding within the
    table defined by the key.
    """

    features: list[Feature] = Field(default_factory=list)
    """List of features attached to the token. Allowed to be empty.

    NOTE: Features with zero weights are ignored in practice but are allowed.
    NOTE: Duplicate features shouldn't be passed, but are technically allowed.
    """

    is_abstract: bool = False
    """Whether the token represents an abstract concept.

    Why would a token be abstract?

    The majority of tokens in a string will simply be spans of characters and would not
    be considered abstract. Abstract tokens would refer to task tokens, conceptual
    targets (i.e. a language is a conceptual target), or special tokens (i.e. span
    tokens at the beginning of a sentence).
    """

    def __len__(self) -> Annotated[int, Field(ge=0)]:
        """Length of the token value. Abstract tokens have zero-length."""
        return len(self.value) * (not self.is_abstract)

    def as_feature(
        self,
        name: Annotated[str, Field(min_length=1, max_length=255)] | None = None,
        weight: Annotated[float, Field(ge=0)] = 1.0,
    ) -> Feature:
        """Transforms a token into a feature."""
        return Feature(
            name=self.key if name is None else name,
            token=self,
            weight=weight,
        )


class Feature(NamedTuple):
    """A feature is an abstract token with a feature name and a weight."""

    name: Annotated[str, Field(min_length=1, max_length=255)]
    """What the feature represents, e.g. `INPUT_LANGUAGE`.

    If we are performing machine translation, and we would like to fine-tune on a
    particular language pair, it may be helpful to provide the task token with features
    representing the input and target languages. Since the language tokens would have
    the same keys, it is helpful there to provide them with a name to differentiate what
    the features represent.
    """

    weight: Annotated[float, Field(ge=0, allow_inf_nan=False)]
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

    token: Token
    """The 'value' of the feature, which is a token itself.

    A feature may have a token that itself has features.
    """


SpanToken = partial(Token, key=TokenType.SPAN, features=[], is_abstract=False)
"""A span token represents a span of text, typically used for inputs."""


class FeatureError(CasprError):
    """Raise when a feature-related error occurs."""
