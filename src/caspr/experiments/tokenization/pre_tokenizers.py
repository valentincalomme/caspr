import json
from pathlib import Path

from tokenizers import pre_tokenizers

from .sample_text import texts

# See for more info: https://huggingface.co/docs/tokenizers/api/pre-tokenizers
raw_pre_tokenizers: dict[str, pre_tokenizers.PreTokenizer] = {
    "BertPreTokenizer": pre_tokenizers.BertPreTokenizer(),
    "Whitespace": pre_tokenizers.Whitespace(),
}


def run() -> None:
    """Run the various tokenizers and export the results to a file for analysis."""
    tokenized: dict[str, list[tuple[str, list[str]]]] = {}

    for language, sentences in texts.items():
        for sentence in sentences:
            tokenized[language.value + ": " + sentence] = [
                (name, [t for t, _ in pre_tokenizer.pre_tokenize_str(sentence)])
                for name, pre_tokenizer in raw_pre_tokenizers.items()
            ]

    with Path("hello.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                key: value
                for key, value in tokenized.items()
                if len({tuple(tokens) for _, tokens in value}) > 1
            },
            file,
            indent=4,
            sort_keys=True,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    run()
