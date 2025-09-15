import re

pattern = re.compile(
    r"""
        (?<=[a-z])      # preceded by lowercase
        (?=[A-Z])       # followed by uppercase
        |               #   OR
        (?<=[A-Z])       # preceded by lowercase
        (?=[A-Z][a-z])  # followed by uppercase, then lowercase
    """,
    re.VERBOSE,
)


def camel_to_snake(name: str) -> str:
    """Turn camel case strings into snake case."""
    return pattern.sub("_", name.strip()).lower()
