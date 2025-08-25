import tempfile
from pathlib import Path

from caspr.tokenizer import PreTrainedTokenizer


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
