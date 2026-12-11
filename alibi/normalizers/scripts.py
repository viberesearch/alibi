"""Mixed-script OCR tokens: fold look-alike letters to one script.

OCR reads a Greek word such as ``KYΠΡΟΣ`` as ``KYΠРОΣ`` (Latin K and Y, Greek
Π and Σ, Cyrillic Р and О). A word whose letters belong to two or more of
Latin, Greek and Cyrillic is folded to the one script that can hold every one
of its letters, either as its own letter or as a look-alike. A word that no
single script can hold, or that two scripts hold equally well, is left alone.
Single-script words never change.
"""

from __future__ import annotations

import re
import unicodedata

LATIN = "latin"
GREEK = "greek"
CYRILLIC = "cyrillic"
_SCRIPTS = (LATIN, GREEK, CYRILLIC)

# Look-alike letters as (latin, greek, cyrillic) rows; "" = no look-alike.
_ROWS = (
    ("A", "Α", "А"),
    ("B", "Β", "В"),
    ("C", "", "С"),
    ("E", "Ε", "Е"),
    ("H", "Η", "Н"),
    ("I", "Ι", "І"),
    ("K", "Κ", "К"),
    ("M", "Μ", "М"),
    ("N", "Ν", ""),
    ("O", "Ο", "О"),
    ("P", "Ρ", "Р"),
    ("T", "Τ", "Т"),
    ("X", "Χ", "Х"),
    ("Y", "Υ", "У"),
    ("Z", "Ζ", ""),
    ("a", "α", "а"),
    ("c", "", "с"),
    ("e", "", "е"),
    ("i", "ι", "і"),
    ("k", "κ", "к"),
    ("o", "ο", "о"),
    ("p", "ρ", "р"),
    ("v", "ν", ""),
    ("x", "χ", "х"),
    ("y", "", "у"),
)

# letter -> {script: look-alike letter in that script}
_LOOKALIKES: dict[str, dict[str, str]] = {}
for _latin, _greek, _cyr in _ROWS:
    _group = {
        script: letter
        for script, letter in zip(_SCRIPTS, (_latin, _greek, _cyr))
        if letter
    }
    for _letter in _group.values():
        _LOOKALIKES[_letter] = _group

_WORD_RE = re.compile(r"[^\W\d_]+")


def letter_script(ch: str) -> str | None:
    """Script of one letter: latin, greek, cyrillic, or None for any other."""
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    if name.startswith("LATIN"):
        return LATIN
    if name.startswith("GREEK"):
        return GREEK
    if name.startswith("CYRILLIC"):
        return CYRILLIC
    return None


def are_lookalikes(a: str, b: str) -> bool:
    """Whether two different letters are the same glyph in two scripts.

    Latin A and Greek Alpha, Latin Y and Cyrillic U: the pairs ``_ROWS`` lists.
    """
    return a != b and b in _LOOKALIKES.get(a, {}).values()


def _fold_to(word: str, target: str) -> str | None:
    """Rewrite ``word`` in ``target`` script, or None if a letter cannot go."""
    out: list[str] = []
    for ch in word:
        if letter_script(ch) == target:
            out.append(ch)
            continue
        mapped = _LOOKALIKES.get(ch, {}).get(target)
        if mapped is None:
            return None
        out.append(mapped)
    return "".join(out)


def _dominant_script(words: list[str]) -> str | None:
    """Script with the most letters in single-script words, None on a tie."""
    counts = dict.fromkeys(_SCRIPTS, 0)
    for word in words:
        scripts = {letter_script(c) for c in word}
        if len(scripts) == 1 and None not in scripts:
            counts[scripts.pop() or ""] += len(word)
    best = max(counts.values())
    leaders = [s for s, n in counts.items() if n == best]
    return leaders[0] if best and len(leaders) == 1 else None


def fold_mixed_script_tokens(text: str | None) -> str:
    """Fold each mixed-script word of ``text`` to a single script.

    Words, digits and punctuation keep their places; only the letters of a
    mixed-script word are rewritten. Returns ``text`` unchanged (or "" for
    None) when no word qualifies.
    """
    if not text:
        return ""
    words = _WORD_RE.findall(text)
    mixed = [w for w in words if len({letter_script(c) for c in w}) > 1]
    if not mixed:
        return text
    context = _dominant_script(words)

    def fold(match: re.Match[str]) -> str:
        word = match.group(0)
        scripts = {letter_script(c) for c in word}
        if len(scripts) < 2 or None in scripts:
            return word
        options = {t: f for t in _SCRIPTS if (f := _fold_to(word, t)) is not None}
        if not options:
            return word
        if len(options) == 1:
            return next(iter(options.values()))
        # Several scripts can hold the word: the line's own script when the
        # word already has a letter of it (a Greek address stays Greek), else
        # the one the word mostly is.
        own = {t: sum(letter_script(c) == t for c in word) for t in options}
        if context in options and own[context]:
            return options[context]
        best = max(own.values())
        leaders = [t for t in options if own[t] == best]
        if len(leaders) == 1:
            return options[leaders[0]]
        if context in leaders:
            return options[context]
        return word

    return _WORD_RE.sub(fold, text)
