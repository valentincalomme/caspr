from datasets import load_dataset


class Wikipedia:
    __slots__ = ("__dataset",)

    def __init__(self, language: str) -> None:
        self.__dataset = load_dataset("wikimedia/wikipedia", f"20231101.{language}")
