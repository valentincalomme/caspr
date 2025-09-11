"""Defines various implementations of the encoder protocol."""

from ._base import Encoder
from ._convolutional import ConvolutionalEncoder
from ._recurrent import RecurrentEncoder
from ._transformer import TransformerEncoder

__all__ = ("ConvolutionalEncoder", "Encoder", "RecurrentEncoder", "TransformerEncoder")
