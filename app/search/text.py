"""Language-independent text normalisation and tokenisation for keyword search.

Keyword search (and Ctrl+F) needs to split text into words. Splitting on
spaces works for most scripts (Latin, Cyrillic, Greek, Arabic, Devanagari...),
but Chinese, Japanese and Thai are written without spaces between words. A
tokeniser for every language would need a dictionary per language, so we use
a common trick instead: for those scripts we emit overlapping pairs of
characters (bigrams). "東京大学" becomes "東京", "京大", "大学", which matches
the bigrams of a query like "東京" without knowing where the words end.

Characters are classified with Unicode categories, so this works for any
script Unicode knows about: letters (L*), combining marks (M*, e.g. the vowel
signs of Hindi) and numbers (N*) are word characters, everything else
separates words.
"""

from __future__ import annotations

import unicodedata

# Scripts written without spaces between words: emit character bigrams.
_NO_SPACE_RANGES = [
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x0E00, 0x0E7F),  # Thai
    (0x0E80, 0x0EFF),  # Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
]


def is_no_space_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _NO_SPACE_RANGES)


def is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def normalize(text: str) -> str:
    """Unicode NFKC (e.g. full-width "ＡＢＣ" -> "ABC", ligature "ﬁ" -> "fi") + case folding.

    casefold() is a stronger lower() that also handles cases like German "ß" -> "ss".
    """
    return unicodedata.normalize("NFKC", text).casefold()


def _split_runs(text: str) -> list[str]:
    """Split normalised text into runs of word characters."""
    runs, current = [], []
    for ch in text:
        if is_word_char(ch):
            current.append(ch)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


def tokenize(text: str) -> list[str]:
    """Return search tokens for any language.

    >>> tokenize("Remote-Work Policy, 2026!")
    ['remote', 'work', 'policy', '2026']
    >>> tokenize("Straße")
    ['strasse']
    >>> tokenize("東京大学")
    ['東京', '京大', '大学']
    """
    tokens: list[str] = []
    for run in _split_runs(normalize(text)):
        # A run can mix scripts, e.g. "AI東京": split it at script changes.
        segment, segment_no_space = [], None
        for ch in run:
            ns = is_no_space_char(ch)
            if segment and ns != segment_no_space:
                tokens.extend(_segment_tokens("".join(segment), segment_no_space))
                segment = []
            segment.append(ch)
            segment_no_space = ns
        if segment:
            tokens.extend(_segment_tokens("".join(segment), segment_no_space))
    return tokens


def _segment_tokens(segment: str, no_space: bool) -> list[str]:
    if not no_space:
        return [segment]
    if len(segment) == 1:
        return [segment]
    return [segment[i : i + 2] for i in range(len(segment) - 1)]
