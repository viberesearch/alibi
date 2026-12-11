"""Check digits of registration IDs (tax ids) whose format carries one.

Two ids that both pass their check digit and differ belong to two vendors;
fuzzy matching of ids is only for an OCR misread, which usually breaks the
check digit. Formats:

- RU ИНН, 10 digits (legal entity) and 12 digits (individual / sole trader)
- KZ БИН / ИИН, 12 digits

A 12-digit id counts as valid when it passes either the RU or the KZ rule.
Other formats (EU VAT numbers and the like) have no check here.
"""

from __future__ import annotations

import re

_RU10_WEIGHTS = (2, 4, 10, 3, 5, 9, 4, 6, 8)
_RU12_WEIGHTS_11 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
_RU12_WEIGHTS_12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
_KZ_WEIGHTS_1 = tuple(range(1, 12))
_KZ_WEIGHTS_2 = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
_COUNTRY_PREFIX_RE = re.compile(r"^(RU|KZ)")


def _weighted(digits: list[int], weights: tuple[int, ...]) -> int:
    return sum(d * w for d, w in zip(digits, weights))


def _ru10_valid(d: list[int]) -> bool:
    return _weighted(d, _RU10_WEIGHTS) % 11 % 10 == d[9]


def _ru12_valid(d: list[int]) -> bool:
    return (
        _weighted(d, _RU12_WEIGHTS_11) % 11 % 10 == d[10]
        and _weighted(d, _RU12_WEIGHTS_12) % 11 % 10 == d[11]
    )


def _kz12_valid(d: list[int]) -> bool:
    check = _weighted(d, _KZ_WEIGHTS_1) % 11
    if check == 10:
        check = _weighted(d, _KZ_WEIGHTS_2) % 11
        if check == 10:
            return False
    return check == d[11]


def registration_checksum_valid(value: str | None) -> bool | None:
    """Whether a registration id passes its check digit.

    Returns True or False for an RU ИНН (10/12 digits) or a KZ БИН/ИИН
    (12 digits, an optional "RU"/"KZ" prefix allowed), and None for any other
    format, which has no check digit known here.
    """
    if not value:
        return None
    bare = _COUNTRY_PREFIX_RE.sub("", value.strip().upper().replace(" ", ""))
    if not bare.isdigit():
        return None
    digits = [int(c) for c in bare]
    if len(digits) == 10:
        return _ru10_valid(digits)
    if len(digits) == 12:
        return _ru12_valid(digits) or _kz12_valid(digits)
    return None


def both_checksum_valid(a: str | None, b: str | None) -> bool:
    """Whether both ids pass their check digit (so differing ids never match)."""
    return registration_checksum_valid(a) is True and (
        registration_checksum_valid(b) is True
    )


# EU VAT number formats after the country prefix (VIES formats).
EU_VAT_FORMATS: dict[str, str] = {
    "AT": r"U\d{8}",
    "BE": r"[01]\d{9}",
    "BG": r"\d{9,10}",
    "CY": r"\d{8}[A-Z]",
    "CZ": r"\d{8,10}",
    "DE": r"\d{9}",
    "DK": r"\d{8}",
    "EE": r"\d{9}",
    "EL": r"\d{9}",
    "ES": r"[A-Z0-9]\d{7}[A-Z0-9]",
    "FI": r"\d{8}",
    "FR": r"[A-Z0-9]{2}\d{9}",
    "HR": r"\d{11}",
    "HU": r"\d{8}",
    "IE": r"\d[A-Z0-9+*]\d{5}[A-Z]{1,2}",
    "IT": r"\d{11}",
    "LT": r"\d{9}|\d{12}",
    "LU": r"\d{8}",
    "LV": r"\d{11}",
    "MT": r"\d{8}",
    "NL": r"\d{9}B\d{2}",
    "PL": r"\d{10}",
    "PT": r"\d{9}",
    "RO": r"\d{2,10}",
    "SE": r"\d{12}",
    "SI": r"\d{8}",
    "SK": r"\d{10}",
}
# Greece prints EL in VIES and GR on receipts.
EU_VAT_FORMATS["GR"] = EU_VAT_FORMATS["EL"]

_CY_ODD = (1, 0, 5, 7, 9, 13, 15, 17, 19, 21)


def afm_valid(digits: str | None) -> bool:
    """Whether nine digits pass the Greek ΑΦΜ (AFM) check digit.

    The ninth digit equals ``(sum(d_i * 2**(9 - i)) for i = 1..8) mod 11 mod 10``.
    All zeros is not an AFM. A random nine-digit number passes 1 time in 10.
    """
    if not digits or len(digits) != 9 or not digits.isdigit() or digits == "0" * 9:
        return False
    total = sum(int(c) << (8 - i) for i, c in enumerate(digits[:8]))
    return total % 11 % 10 == int(digits[8])


def _cy_check_letter(digits: str) -> str:
    """The check letter of a Cypriot VAT/TIC number's eight digits."""
    total = sum(_CY_ODD[int(c)] if i % 2 == 0 else int(c) for i, c in enumerate(digits))
    return chr(ord("A") + total % 26)


def cy_check_letter(digits: str) -> str:
    """The check letter of a Cypriot VAT/TIC number's eight digits."""
    return _cy_check_letter(digits)


def eu_vat_valid(value: str | None) -> bool | None:
    """Whether an EU VAT number fits its country's format.

    Returns None when the value has no EU country prefix, except a bare
    Cypriot-shaped number (eight digits and a letter), which is checked as
    Cypriot. Cypriot numbers must also carry the right check letter, and Greek
    (EL/GR) numbers the right AFM check digit, so a misread digit fails
    (CY1043131S, CY10431312S, EL800799212). Not used for
    identity matching: a Cypriot VAT and TIC of one company both pass.
    """
    if not value:
        return None
    v = value.strip().upper().replace(" ", "")
    country = v[:2] if v[:2] in EU_VAT_FORMATS else None
    if country is None:
        if not re.fullmatch(EU_VAT_FORMATS["CY"], v):
            return None
        country, v = "CY", "CY" + v
    body = v[2:]
    if not re.fullmatch(EU_VAT_FORMATS[country], body):
        return False
    if country == "CY":
        return _cy_check_letter(body[:8]) == body[8]
    if country in ("EL", "GR"):
        return afm_valid(body)
    return True


def eu_vat_country(value: str | None) -> str | None:
    """The country of a prefixed EU VAT number that passes ``eu_vat_valid``.

    Greece is returned as GR (its receipts' code), whatever the prefix. A
    bare number of the Cypriot shape counts as Cypriot only with the right
    check letter (a random string has it 1 time in 26).
    """
    if not value:
        return None
    v = value.strip().upper().replace(" ", "")
    if eu_vat_valid(v) is not True:
        return None
    if v[:2] not in EU_VAT_FORMATS:
        return "CY"  # bare, passed the Cypriot check letter
    return "GR" if v[:2] == "EL" else v[:2]


# Digits an OCR engine reads for one another on a receipt.
_OCR_DIGIT_PAIRS = (
    ("0", "6"),
    ("0", "8"),
    ("1", "7"),
    ("5", "6"),
    ("3", "8"),
    ("2", "7"),
)
_OCR_DIGIT_SWAPS: dict[str, tuple[str, ...]] = {}
for _a, _b in _OCR_DIGIT_PAIRS:
    _OCR_DIGIT_SWAPS[_a] = _OCR_DIGIT_SWAPS.get(_a, ()) + (_b,)
    _OCR_DIGIT_SWAPS[_b] = _OCR_DIGIT_SWAPS.get(_b, ()) + (_a,)

_CY_SHAPE_RE = re.compile(r"(?:CY)?(\d{8})([A-Z]?)")


def cy_registration_candidates(value: str | None) -> list[str]:
    """Cypriot registrations one OCR-confusable digit away from ``value``.

    For a Cypriot-shaped number (eight digits, optional letter) that fails its
    check letter, or lost its letter: every number reached by changing one
    digit to a digit OCR confuses with it (0/6, 0/8, 1/7, 5/6, 3/8, 2/7) whose
    check letter is right, written as eight digits and the letter. Empty for a
    valid number, a value of another shape, or when no such number exists.

    A suggestion only: the digits and the name are evidence, never a rewrite.
    """
    if not value:
        return []
    m = _CY_SHAPE_RE.fullmatch(value.strip().upper().replace(" ", ""))
    if not m:
        return []
    digits, letter = m.groups()
    if letter and _cy_check_letter(digits) == letter:
        return []
    found: set[str] = set()
    for i, ch in enumerate(digits):
        for swap in _OCR_DIGIT_SWAPS.get(ch, ()):
            cand = digits[:i] + swap + digits[i + 1 :]
            cand_letter = _cy_check_letter(cand)
            if not letter or cand_letter == letter:
                found.add(cand + cand_letter)
    return sorted(found)
