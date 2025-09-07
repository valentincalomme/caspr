from torch import nn

from caspr.embedder import Embedder
from caspr.encoder import Encoder


class CasprNetwork(nn.Module):
    """CASPr network with its various components."""

    __slots__ = ("__embedder", "__encoder")

    def __init__(self, embedder: Embedder, encoder: Encoder) -> None:
        super().__init__()
        self.__embedder = embedder
        self.__encoder = encoder

    @property
    def embedder(self) -> Embedder:
        """CASPr's embedder."""
        return self.__embedder

    @property
    def encoder(self) -> Encoder:
        """CASPr's encoder."""
        return self.__encoder
