from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Set as AbstractSet


class Token:
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    __slots__ = ("__features", "__key", "__value")

    class __Args(TypedDict, total=False):
        """Attributes whose value can be fixed at the class level.

        NOTE: See `Token.__init_subclass__` for the full explanation about this design.
        """

        key: str
        features: AbstractSet[Feature]

    __fixed_args__ = __Args()
    """Dictionary containing class-level fixed attribute values. May be empty."""

    def __init__(
        self,
        value: str,
        *,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
    ) -> None:
        if "key" in self.__fixed_args__:
            warnings.warn("Attempted to modify a fixed key.", stacklevel=2)

        if "features" in self.__fixed_args__:
            warnings.warn("Attempted to modify fixed features.", stacklevel=2)

        self.__value = value or None
        self.__key = self.__fixed_args__.get("key", key) or None
        self.__features = self.__fixed_args__.get("features", features) or None

    def __init_subclass__(
        cls,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
        **kwargs: dict[str, Any],
    ) -> None:
        """Allows fixing the values of some attributes at the class level.

        Whilst absolutely optional, this feature is meant improve developer experience
        by allowing the easy creation of "partial-like" `Token` classes, which should
        remove some boiler-plate code and improve overall readability when debugging.

        Let's look at the following scenario: You want to create various task tokens.
        All task tokens should have the same key, and you also want them to have some
        features such as the task type (i.e. classification, sequence tagging, etc.)

        ```
        class Task(Token, key="Task"): ...


        class TaskType(Token, key="TaskType"): ...


        class ClassificationTask(
            Task, features={Feature(TaskType("classification"))}
        ): ...


        language_detection = ClassificationTask("language_detection")
        sentiment_analysis = ClassificationTask("sentiment_analysis")
        ```

        Instead of this:
        ```
        language_detection = Token(
            "language_detection",
            key="Task",
            features={Feature(Token("classification", key="TaskType"))},
        )

        sentiment_analysis = Token(
            "sentiment_analysis",
            key="Task",
            features={Feature(Token("classification", key="TaskType"))},
        )
        ```

        Which means that once the `Token` subclasses have been defined, creating a new
        specific token can be done as a one-liner as opposed to having to recreate the
        full structure, which is convenient, especially if you deal with multiple
        features each time.

        And, on top of that, when debugging, the `language_detection` token will be
        clearly shown as a `ClassificationTask` instead of just another `Token`, making
        it more interpretable.
        """
        super().__init_subclass__(**kwargs)

        if key is None and features is None:
            return

        cls.__fixed_args__ = cls.__Args(**cls.__fixed_args__)

        if key is not None:
            cls.__fixed_args__["key"] = key

        if features is not None:
            cls.__fixed_args__["features"] = features

    @property
    def key(self) -> str:
        """The token's key.

        A token's key can be used to differentiate identical values. For instance, a
        token with the value "english" could represent a substring in an input, but it
        could also represent the english language as a concept and be used as a target
        or even feature.

        You could argue that you could turn the latter into a special token like <EN>,
        but it would require some logic to know whether a value is a raw substring or
        a special token, and it could potentially create clashes.

        Having a key also offers a natural way to point to a particular embedding table
        without needing additional logic on the token's value.
        """
        return self.__fixed_args__.get("key", self.__key) or ""

    @property
    def value(self) -> str:
        """The token's value, which can represent a substring, a concept, etc.

        In practice, this is the value that is used to point to a particular embedding
        in a table.

        NOTE: even though a value is allowed to be an empty string, it's advised to give
        it a descriptive value.
        """
        return self.__value or ""

    @property
    def features(self) -> AbstractSet[Feature]:
        """The token's features, allowed to be empty.

        A token may have features which provide additional context as to what this token
        represents. For instance, a character could have features describing whether
        it's a vowel or consonnant, what script it comes from, if it's a digit, letter,
        punctuation, whitespace, emoji, etc.

        As a `Feature` object contains a `Token`, features can be defined on multiple
        levels, and a feature itself can have features.
        """
        return self.__fixed_args__.get("features", self.__features) or set()

    @property
    def depth(self) -> int:
        """How many levels of features this token has.

        NOTE: For performance, it's advised to keep depth low.
        """
        if len(self.features) == 0:
            return 0

        return 1 + max(feature.token.depth for feature in self.features)

    def prune(self, depth: int, *, _current_depth: int = 0) -> Token:
        """Prune the token's features to a certain depth.

        This can be helpful in scenarios where, for performance, or other reasons, we'd
        like to ensure that tokens have a maximum depth.

        NOTE: setting `depth` to 0 effectively removes all features from the token.
        """
        if depth < 0:
            msg = f"Invalid {depth=}. Must be positive."
            raise ValueError(msg)

        if _current_depth < depth:
            for feature in self.features:
                feature.token.prune(depth=depth, _current_depth=_current_depth + 1)

        if _current_depth == depth:
            self.__features = None

        return self

    def add(self, features: Iterable[Feature]) -> Token:
        """Add features to the token."""
        self.__features = set(*self.features, *features)
        if len(self.__features) == 0:
            self.__features = None  # release memory
        return self


class Feature:
    """A feature is an abstract token with a feature name and a weight."""

    def __init__(
        self, token: Token, name: str | None = None, weight: float | None = None
    ) -> None:
        self.__token = token
        self.__name = name if name != "" else None
        self.__weight = weight if weight != 1.0 else None

    @property
    def token(self) -> Token:
        """The feature's 'value' represented by a token."""
        return self.__token

    @property
    def name(self) -> str:
        """The feature's 'key'."""
        return self.__name if self.__name is not None else self.token.key

    @property
    def weight(self) -> float:
        """Weight attached to that particular feature. Cannot be negative."""
        return self.__weight if self.__weight is not None else 1.0
