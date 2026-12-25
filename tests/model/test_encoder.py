"""Tests of the encoder."""

import pytest
import torch

from caspr.model.batch import Places
from caspr.model.encoder import TransformerEncoder


@pytest.fixture
def encoder() -> TransformerEncoder:
    """A tiny encoder with random weights."""
    return TransformerEncoder(size=16, layers=2, heads=2, dropout=0.0)


@pytest.mark.spec("ENCODER-1")
def test_filling_up_has_no_influence(encoder: TransformerEncoder, places: Places, filled_up: Places) -> None:
    """An example gets the same vectors alone and in a batch with longer ones."""
    vectors = torch.randn(1, 6, 16)
    torch.testing.assert_close(encoder(vectors, filled_up)[:, :4], encoder(vectors[:, :4], places))


@pytest.mark.spec("ENCODER-2")
def test_every_token_can_influence_every_other(encoder: TransformerEncoder, places: Places) -> None:
    """The gradient of each token reaches all four, itself included."""
    vectors = torch.randn(1, 4, 16, requires_grad=True)
    encoded = encoder(vectors, places)
    for token in range(4):
        (gradient,) = torch.autograd.grad(encoded[0, token, 0], vectors, retain_graph=True)
        assert (gradient[0].abs().sum(dim=-1) > 0).all()


@pytest.mark.spec("ENCODER-3")
def test_the_order_in_the_array_does_not_matter(encoder: TransformerEncoder, places: Places) -> None:
    """Spans stand behind the characters in the array, but not in the text."""
    vectors, order = torch.randn(1, 4, 16), torch.tensor([3, 0, 2, 1])
    shuffled = Places(starts=places.starts[:, order], ends=places.ends[:, order], present=places.present)
    torch.testing.assert_close(
        encoder(vectors[:, order], shuffled), encoder(vectors, places)[:, order], atol=1e-5, rtol=1e-5
    )


@pytest.mark.spec("ENCODER-4")
def test_layers_do_not_share_weights() -> None:
    """The old code repeated one layer, which looks deeper than it is."""

    def count(layers: int) -> int:
        encoder = TransformerEncoder(size=16, layers=layers, heads=2, dropout=0.0)
        return sum(weights.numel() for weights in encoder.parameters())

    assert count(3) - count(2) == count(2) - count(1) > 0


@pytest.mark.spec("ENCODER-5")
def test_the_layers_get_numbers_of_about_one(encoder: TransformerEncoder, places: Places) -> None:
    """A vector of length 1 and size 16 has length 4 when it reaches the first layer."""
    seen: list[torch.Tensor] = []
    encoder.layers[0].register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    vectors = torch.nn.functional.normalize(torch.randn(1, 4, 16), dim=-1)
    encoder(vectors, places)
    torch.testing.assert_close(seen[0].norm(dim=-1), torch.full((1, 4), 4.0))
