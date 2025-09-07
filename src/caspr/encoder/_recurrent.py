from __future__ import annotations

from typing import ClassVar, Literal, Required, TypedDict, Unpack, cast, overload

from torch import nn

from ._base import Encoder


class RecurrentEncoder(Encoder):
    """Encoder based on a recurrent neural network (RNN)."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    defaults: ClassVar[OptionalArgs] = {"input_size": 32, "hidden_size": 32}

    @overload
    def __init__(
        self, cell_type: Literal["gru"], **kwargs: Unpack[GruArgs]
    ) -> None: ...

    @overload
    def __init__(
        self, cell_type: Literal["lstm"], **kwargs: Unpack[LstmArgs]
    ) -> None: ...

    def __init__(self, cell_type: Literal["gru", "lstm"], **kwargs: object) -> None:
        arguments: GruArgs | LstmArgs = (
            cast("LstmArgs", {**self.defaults, **kwargs})
            if cell_type == "lstm"
            else cast("GruArgs", {**self.defaults, **kwargs})
        )

        super().__init__(
            in_dim=arguments["input_size"], out_dim=arguments["hidden_size"]
        )

        self.__encoder = (nn.LSTM if cell_type == "lstm" else nn.GRU)(**arguments)


class RequiredArgs(TypedDict, total=False):
    input_size: Required[int]
    hidden_size: Required[int]


class OptionalArgs(RequiredArgs, total=False):
    num_layers: int
    bias: bool
    batch_first: bool
    dropout: float
    bidirectional: bool
    device: object | None
    dtype: object | None


class LstmArgs(OptionalArgs, total=False):
    proj_size: int


class GruArgs(OptionalArgs, total=False): ...
