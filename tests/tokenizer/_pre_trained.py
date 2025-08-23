import importlib
import tempfile
from pathlib import Path

import pytest


def test_caching_with_pre_trained_tokenizers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure that caching works with pre-trained tokenizers."""
    with tempfile.TemporaryDirectory() as temp_dir:
        mod = importlib.import_module("caspr.tokenizer._pre_trained")

        mod.PreTrainedTokenizer.cache_folder = Path(temp_dir)

        def mock_from_pretrained(_: str) -> object:
            return mod.HFTokenizer.from_file("tests/assets/minimal-tokenizer.json")

        monkeypatch.setattr(
            mod.HFTokenizer, "from_pretrained", staticmethod(mock_from_pretrained)
        )

        # Mock loading the tokenizer from the internet
        mod.PreTrainedTokenizer("bert-base-uncased", cached=True)
        # Now that the model is available in the temp dir, load it again from file
        mod.PreTrainedTokenizer("bert-base-uncased", cached=True)
        # Try downloading it again, without using the cache
        mod.PreTrainedTokenizer("bert-base-uncased", cached=False)
