"""
Wordlist loading and programmatic filtering.

Source: /usr/share/dict/words (Webster's 2nd International, ~236k entries)
We strip proper nouns (capitalised) and non-alpha entries, leaving ~210k
clean lowercase English words.

Criteria exposed here are used by the constrained decoder to decide which
words are valid targets.  Each criterion is a plain callable: str -> bool.
"""

from __future__ import annotations

import re
from pathlib import Path
from functools import cache

DICT_PATH = Path("/usr/share/dict/words")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@cache
def load_words(min_len: int = 1, max_len: int | None = None) -> frozenset[str]:
    """
    Return the base wordlist: lowercase, alphabetic only, no proper nouns.
    Cached so subsequent calls are free.
    """
    words = set()
    with DICT_PATH.open() as f:
        for line in f:
            w = line.strip()
            if not w.isalpha():        # drop hyphenated, accented, etc.
                continue
            if w[0].isupper():         # drop proper nouns
                continue
            if len(w) < min_len:
                continue
            if max_len is not None and len(w) > max_len:
                continue
            words.add(w.lower())
    return frozenset(words)


# ---------------------------------------------------------------------------
# Criteria  (str -> bool, composable)
# ---------------------------------------------------------------------------

def no_char(banned: str):
    """Words that do not contain any of the banned characters."""
    banned = banned.lower()
    def criterion(word: str) -> bool:
        return not any(c in word for c in banned)
    criterion.__name__ = f"no_char({banned!r})"
    return criterion


def only_chars(allowed: str):
    """Words composed entirely of the allowed characters."""
    allowed_set = set(allowed.lower())
    def criterion(word: str) -> bool:
        return all(c in allowed_set for c in word)
    criterion.__name__ = f"only_chars({allowed!r})"
    return criterion


def is_palindrome(word: str) -> bool:
    return word == word[::-1]


def reversed_is_word(wordset: frozenset[str] | None = None):
    """
    Words whose reverse is also in the wordlist.
    Pass a custom wordset, or None to use the default load_words().
    Note: palindromes satisfy this too.
    """
    def criterion(word: str) -> bool:
        ws = wordset if wordset is not None else load_words()
        return word[::-1] in ws
    criterion.__name__ = "reversed_is_word"
    return criterion


def min_length(n: int):
    def criterion(word: str) -> bool:
        return len(word) >= n
    criterion.__name__ = f"min_length({n})"
    return criterion


def max_length(n: int):
    def criterion(word: str) -> bool:
        return len(word) <= n
    criterion.__name__ = f"max_length({n})"
    return criterion


def matches_pattern(pattern: str):
    """
    Words matching a regex pattern, e.g. r'^[aeiou]' for vowel-starting.
    """
    rx = re.compile(pattern)
    def criterion(word: str) -> bool:
        return bool(rx.search(word))
    criterion.__name__ = f"matches_pattern({pattern!r})"
    return criterion


def all_of(*criteria):
    """Combine multiple criteria with AND."""
    def criterion(word: str) -> bool:
        return all(c(word) for c in criteria)
    names = ", ".join(getattr(c, "__name__", repr(c)) for c in criteria)
    criterion.__name__ = f"all_of({names})"
    return criterion


def any_of(*criteria):
    """Combine multiple criteria with OR."""
    def criterion(word: str) -> bool:
        return any(c(word) for c in criteria)
    names = ", ".join(getattr(c, "__name__", repr(c)) for c in criteria)
    criterion.__name__ = f"any_of({names})"
    return criterion


# ---------------------------------------------------------------------------
# Filtered wordset helper
# ---------------------------------------------------------------------------

def filtered_words(*criteria, **load_kwargs) -> frozenset[str]:
    """Return words from the base list that satisfy all given criteria."""
    base = load_words(**load_kwargs)
    combined = all_of(*criteria) if criteria else (lambda w: True)
    return frozenset(w for w in base if combined(w))


# ---------------------------------------------------------------------------
# Quick stats / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    base = load_words()
    print(f"Base wordlist: {len(base):,} words")

    sets = {
        "no e":               filtered_words(no_char("e")),
        "palindromes":        filtered_words(is_palindrome),
        "reversed is word":   filtered_words(reversed_is_word()),
        "palindromes (len≥4)":filtered_words(is_palindrome, min_length(4)),
        "no e, len≥4":        filtered_words(no_char("e"), min_length(4)),
    }

    for label, ws in sets.items():
        sample = sorted(ws)[:8]
        print(f"\n{label}: {len(ws):,} words")
        print(f"  sample: {sample}")
