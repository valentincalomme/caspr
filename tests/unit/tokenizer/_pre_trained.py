from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from caspr.tokenizer import PreTrainedTokenizer
from tests.strategies.tokenizer import pre_trained_tokenizers


@settings(max_examples=20, suppress_health_check=[HealthCheck.too_slow])
@example(text="Č𪖤¤|9Ŀ", tokenizer=PreTrainedTokenizer("Hailay/geez-tokenizer")).via(
    "Edge case for coverage"
)
@example(tokenizer=PreTrainedTokenizer("facebook/blenderbot-1B-distill"), text="00")
@given(
    tokenizer=pre_trained_tokenizers(),
    text=st.text(st.characters(blacklist_categories=["C"])),
)
def test_lossless_tokenization(tokenizer: PreTrainedTokenizer, text: str) -> None:
    """Ensure that tokenization is lossless."""
    tokens = list(tokenizer(text, safe=True))

    assert all(len(token.value) > 0 for token in tokens)
    assert "".join(token.value for token in tokenizer(text)) == text
    assert repr(tokenizer)


@settings(max_examples=20, deadline=None)
@given(model=st.sampled_from(list(PreTrainedTokenizer.supported_models())))
def test_pretrained_vocabulary(model: str) -> None:
    tokenizer = PreTrainedTokenizer(model)

    assert len(tokenizer.vocabulary) > 0


def test_caching_with_pre_trained_tokenizers() -> None:
    """Ensure that caching works with pre-trained tokenizers."""
    with tempfile.TemporaryDirectory() as temp_dir:
        PreTrainedTokenizer.cache_folder = Path(temp_dir)
        local_index = Path("tests/assets")

        # Mock loading the tokenizer from the internet
        PreTrainedTokenizer("minimal-tokenizer", cached=True, index=local_index)
        # Now that the model is available in the temp dir, load it again from file
        PreTrainedTokenizer("minimal-tokenizer", cached=True, index=local_index)
        # Try downloading it again, without using the cache
        PreTrainedTokenizer("minimal-tokenizer", cached=False, index=local_index)
