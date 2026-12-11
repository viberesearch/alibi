"""Whether two printed addresses name the same branch.

A chain prints a different address on each branch's receipts, and one branch's
address is printed with OCR noise, a postcode, a PO box, an abbreviation or
only the street. The identity of a chain keeps one address only while every
document under it names the same branch; this module decides that.

Two addresses name the same branch when they

* do not give different house numbers (the numbers they both print overlap, or
  one of them prints none), and
* have all the street words of the shorter one (letters only, four or more of
  them, not a country, a Cyprus city or a generic word such as "street",
  spelled alike up to one OCR slip) in the longer one. A shared house number or
  city is not enough: other streets share them.

The test is deliberately strict: addresses it cannot tie together count as
different branches, and the caller then leaves the stored address alone.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# Words that name a place or a kind of address part, never one branch.
_GENERIC_WORDS = frozenset(
    {
        "address",
        "avenue",
        "branch",
        "building",
        "code",
        "cyprus",
        "floor",
        "boulevard",
        "caddesi",
        "gasse",
        "greece",
        "leoforos",
        "odos",
        "platz",
        "prospektas",
        "sokak",
        "strasse",
        "straße",
        "limassol",
        "larnaca",
        "lefkosia",
        "nicosia",
        "pafos",
        "paphos",
        "post",
        "road",
        "shop",
        "store",
        "street",
        "strovolos",
        "tele",
        "russia",
        "корп",
        "корпус",
        "москва",
        "москвы",
        "область",
        "помещение",
        "россия",
        "строение",
        "улица",
        "пом",
        "обл",
        "бульвар",
        "набережная",
        "переулок",
        "площадь",
        "проспект",
        "шоссе",
        "λεωφόρος",
        "οδός",
    }
)
_WORD_RE = re.compile(r"[^\W\d_]+")
_NUMBER_RE = re.compile(r"\d{1,3}[^\W\d_]?")
_WORD_SIMILARITY = 0.8
# A Greek postcode is printed in groups ("546 24"); it is not two house numbers.
_GROUPED_POSTCODE_RE = re.compile(r"\b\d{3}\s\d{2}\b")


def _words(address: str) -> list[str]:
    """Street words: letters only, four or more, not generic."""
    return [
        w
        for w in (m.lower() for m in _WORD_RE.findall(address))
        if len(w) >= 4 and w not in _GENERIC_WORDS
    ]


def _numbers(address: str) -> set[str]:
    """House-number tokens (``8``, ``89A``, ``19А``); postcodes and boxes are longer."""
    numbers: set[str] = set()
    address = _GROUPED_POSTCODE_RE.sub(" ", address)
    for token in re.split(r"[\s,;:/()\-]+", address.lower()):
        token = token.strip(".")
        if _NUMBER_RE.fullmatch(token):
            numbers.add(token)
    return numbers


def _similar(a: str, b: str) -> bool:
    # One OCR slip changes a letter or drops one; a word of another length is
    # another word ("Ленинский" is not "Ленинградский").
    return a == b or (
        abs(len(a) - len(b)) <= 1
        and SequenceMatcher(None, a, b).ratio() >= _WORD_SIMILARITY
    )


def _shared(words_a: list[str], words_b: list[str]) -> int:
    """How many of ``words_a`` have a similar word in ``words_b``."""
    return sum(any(_similar(a, b) for b in words_b) for a in words_a)


def same_branch(a: str, b: str) -> bool:
    """Whether two printed addresses name one branch (strict; see module doc)."""
    if a.strip().lower() == b.strip().lower():
        return True
    nums_a, nums_b = _numbers(a), _numbers(b)
    if nums_a and nums_b and not nums_a & nums_b:
        return False
    words_a, words_b = _words(a), _words(b)
    if not words_a or not words_b:
        return False
    if not _shared(words_a, words_b):
        return False
    # Every word of the shorter address must be in the longer one, also when the
    # house numbers agree: "10 Oxford Street, London" and "10 Regent Street,
    # London" share a city and a number, not a branch.
    smaller = words_a if len(words_a) <= len(words_b) else words_b
    larger = words_b if smaller is words_a else words_a
    return _shared(smaller, larger) == len(smaller)


def branch_clusters(addresses: list[str]) -> list[list[str]]:
    """Group addresses that (transitively) name one branch."""
    clusters: list[list[str]] = []
    for address in addresses:
        hits = [c for c in clusters if any(same_branch(address, m) for m in c)]
        merged = [address]
        for cluster in hits:
            merged.extend(cluster)
            clusters.remove(cluster)
        clusters.append(merged)
    return clusters
