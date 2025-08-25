from caspr.tokenizer import PatternTokenizer


def test_pattern_tokenizer_pattern() -> None:
    """Test whether the pattern is changed when set to safe mode."""
    unsafe = PatternTokenizer(r"\d+", safe=False)
    safe = PatternTokenizer(r"\d+", safe=True)
    assert unsafe.pattern != safe.pattern
    assert repr(safe) != repr(unsafe)
