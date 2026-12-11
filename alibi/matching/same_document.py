"""Whether a new OCR reading is of the document a YAML describes.

Used when a source file changed after its YAML was written: the new picture
is read and compared with the stored reading of the original and with the
YAML's own facts. Image hashes cannot do this: on prod (2026-11-10) hundreds
of pairs of different receipts are within dHash distance 2, while a re-save
that is cropped or rotated moves further than that.

All of these are required:

1. Anchors. The YAML's total, date and time, each one the stored reading
   shows, must appear in the new reading: the total in the form the stored
   reading prints it (decimal, or whole as on RU/KZ receipts), read with
   dates and times taken out. A stored reading that shows none of the three
   cannot be checked and is refused.
2. No new dates or times. Every date in the new reading must be in the
   stored reading, as written (05.06 and 06.05 differ), and so must every
   time when the stored reading shows any. Next month's
   invoice repeats last month's date in its period line, and another
   receipt from the same shop has another time.
3. Overlap. The facts found in both readings (amounts, dates, times and long
   digit runs such as receipt numbers), as a share of the larger set, must
   reach ``MIN_OVERLAP``. A receipt and the card slip of the same purchase
   share total, date and time but little else.

Readings are compared as sets of parsed values, so a decimal comma, a
thousands separator, a two-digit year or a repeated line (an OCR loop, the
overlap of two tiles) does not count against a match. An OCR misreading of a
date or time in the new picture makes it refused, which is the safe side.
"""

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from alibi.extraction.ocr_select import amounts_in

_DATE_RE = re.compile(r"(?<!\d)(\d{1,4})[./\-](\d{1,2})[./\-](\d{2,4})(?!\d)")
_TIME_RE = re.compile(
    r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?!\d)(\s*[ap]\.?m\b\.?)?", re.I
)
# A day and month without a year, written before a time ("01/10 14:22").
_DAY_MONTH_NO_YEAR_RE = re.compile(
    r"(?<![\d./\-])(\d{1,2})[./](\d{1,2})(?![\d./\-])(?=\s+\d{1,2}:\d{2})"
)
_ID_RE = re.compile(r"(?<![\d.,])\d{5,}(?![\d.,])")

# Share of the parsed facts that both readings must have.
MIN_OVERLAP = 0.6

# A stored reading with fewer facts than this cannot be compared.
MIN_FACTS = 4

# Month names as whole words, short or full: English, German, Russian
# (genitive), Greek (uppercase receipt forms, with and without accents).
_MONTH_NAMES = [
    ("jan", "january", "jän", "januar", "янв", "января", "ιαν", "ιανουαρίου"),
    ("feb", "february", "februar", "фев", "февраля", "φεβ", "φεβρουαρίου"),
    ("mar", "march", "mär", "märz", "мар", "марта", "μαρ", "μαρτίου"),
    ("apr", "april", "апр", "апреля", "απρ", "απριλίου"),
    ("may", "mai", "мая", "μαϊ", "μαι", "μαΐου", "μαιου"),
    ("jun", "june", "juni", "июн", "июня", "ιουν", "ιουνίου"),
    ("jul", "july", "juli", "июл", "июля", "ιουλ", "ιουλίου"),
    ("aug", "august", "авг", "августа", "αυγ", "αυγούστου"),
    ("sep", "sept", "september", "сен", "сентября", "σεπ", "σεπτεμβρίου"),
    ("oct", "october", "okt", "oktober", "окт", "октября", "οκτ", "οκτωβρίου"),
    ("nov", "november", "ноя", "ноября", "νοε", "νοεμβρίου"),
    ("dec", "december", "dez", "dezember", "дек", "декабря", "δεκ", "δεκεμβρίου"),
]
_MONTHS = {name: i for i, names in enumerate(_MONTH_NAMES, 1) for name in names}
# Letters on neither side, so "01OCT26" is read and "Market" is not.
_MONTH = (
    r"(?<![^\W\d_])("
    + "|".join(sorted(_MONTHS, key=len, reverse=True))
    + r")(?![^\W\d_])\.?"
)
_ORDINAL = r"(?:st|nd|rd|th)?"
_SEP = r"[\s\-./,']*"
_YEAR = rf"{_SEP}(\d{{4}}|\d{{2}})(?![\d:])"
_DAY_MONTH_RE = re.compile(
    rf"(?<![\d.])(\d{{1,2}}){_ORDINAL}{_SEP}{_MONTH}{_YEAR}", re.I
)
_MONTH_DAY_RE = re.compile(rf"{_MONTH}[\s\-.]*(\d{{1,2}}){_ORDINAL}(?!\d){_YEAR}", re.I)

DateToken = tuple[Any, ...]


def _year(y: str) -> int:
    n = int(y)
    return n + 2000 if n < 100 else n


def _as_dates(a: str, b: str, c: str) -> set[date]:
    x, y, z = int(a), int(b), int(c)
    if len(a) == 4:
        candidates = [(x, y, z)]
    else:
        candidates = [(_year(c), y, x), (_year(c), x, y)]
    out: set[date] = set()
    for yy, mm, dd in candidates:
        try:
            out.add(date(yy, mm, dd))
        except ValueError:
            continue
    return out


def _named(day: str, month: str, year: str) -> date | None:
    try:
        return date(_year(year), _MONTHS[month.lower()], int(day))
    except KeyError, ValueError:
        return None


def date_tokens(text: str | None) -> dict[DateToken, set[date]]:
    """Dates as written, each with the dates it can mean.

    "05.06.26" and "05/06/2026" are one token; "06.05.2026" is another,
    although d/m and m/d readings give both the same two dates.
    """
    out: dict[DateToken, set[date]] = {}
    for a, b, c in _DATE_RE.findall(text or ""):
        meant = _as_dates(a, b, c)
        if meant:
            key = (
                ("ymd", int(a), int(b), int(c))
                if len(a) == 4
                else ("dmy", int(a), int(b), _year(c))
            )
            out[key] = meant
    for groups, order in ((_DAY_MONTH_RE, "dmy"), (_MONTH_DAY_RE, "mdy")):
        for g in groups.findall(text or ""):
            d, m, y = g if order == "dmy" else (g[1], g[0], g[2])
            named = _named(d, m, y)
            if named:
                out[("named", named)] = {named}
    for a, b in _DAY_MONTH_NO_YEAR_RE.findall(text or ""):
        # Year 4 stands for "any year" (it has 29 February).
        meant = {
            date(4, mm, dd)
            for dd, mm in ((int(a), int(b)), (int(b), int(a)))
            if 1 <= mm <= 12 and 1 <= dd <= 31 and _valid(4, mm, dd)
        }
        if meant:
            out[("dm", int(a), int(b))] = meant
    return out


def _valid(y: int, m: int, d: int) -> bool:
    try:
        date(y, m, d)
    except ValueError:
        return False
    return True


def _means(meant: set[date], day: date) -> bool:
    return day in meant or (
        _valid(4, day.month, day.day) and day.replace(year=4) in meant
    )


def dates_in(text: str | None) -> set[date]:
    """Every date a reading can mean (both d/m and m/d readings of digits)."""
    return {d for meant in date_tokens(text).values() for d in meant}


def times_in(text: str | None) -> set[tuple[int, int]]:
    """Times of day written HH:MM, 24-hour (seconds ignored, AM/PM applied)."""
    out: set[tuple[int, int]] = set()
    for h, m, ampm in _TIME_RE.findall(text or ""):
        hour = int(h)
        half = ampm.strip().lower()[:1]
        if half == "p" and hour < 12:
            hour += 12
        elif half == "a" and hour == 12:
            hour = 0
        out.add((hour, int(m)))
    return out


def _without_dates_and_times(text: str) -> str:
    text = _DATE_RE.sub(lambda m: " " if _as_dates(*m.groups()) else m.group(0), text)
    return _TIME_RE.sub(" ", text)


def amounts_of(text: str | None, integers: bool = False) -> set[float]:
    """Money amounts, with dates and times taken out first."""
    return amounts_in(_without_dates_and_times(text or ""), integers=integers)


def reading_facts(text: str | None) -> set[tuple[str, Any]]:
    """Amounts, dates, times and long digit runs in a reading, as a set."""
    rest = _without_dates_and_times(text or "")
    facts: set[tuple[str, Any]] = set()
    facts |= {("amount", a) for a in amounts_in(rest) if a}
    facts |= {("date", t) for t in date_tokens(text)}
    facts |= {("time", t) for t in times_in(text)}
    facts |= {("id", i.lstrip("0")) for i in _ID_RE.findall(rest)}
    return facts


def overlap(old_text: str | None, new_text: str | None) -> float:
    """Share of parsed facts the readings have in common, of the larger set."""
    old, new = reading_facts(old_text), reading_facts(new_text)
    larger = max(len(old), len(new))
    return len(old & new) / larger if larger else 0.0


def has_enough_facts(text: str | None) -> bool:
    """Whether a stored reading has enough facts to be compared."""
    return len(reading_facts(text)) >= MIN_FACTS


@dataclass
class SameDocument:
    same: bool
    overlap: float
    missing: list[str]  # why the readings are not taken for one document

    def describe(self) -> str:
        found = f"{self.overlap:.0%} of the amounts, dates and numbers match"
        if self.missing:
            return f"{found}; {'; '.join(self.missing)}"
        return found


def _yaml_total(data: dict[str, Any]) -> float | None:
    for key in ("total", "amount"):
        value = data.get(key)
        if value is None or value == "":
            continue
        try:
            return round(abs(float(value)), 2)
        except TypeError, ValueError:
            return None
    return None


def _yaml_date(data: dict[str, Any]) -> date | None:
    value = data.get("date") or data.get("issue_date")
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10]) if value else None
    except ValueError:
        return None


def _yaml_time(data: dict[str, Any]) -> tuple[int, int] | None:
    found = times_in(str(data.get("time") or ""))
    return next(iter(found)) if found else None


def compare(
    old_text: str | None, new_text: str | None, data: dict[str, Any]
) -> SameDocument:
    """Whether ``new_text`` reads the document of ``old_text`` and ``data``.

    ``data`` is the YAML's extraction (total, date, time). An anchor is
    checked only when the stored reading shows it: a date taken from trip
    context or typed in by the owner cannot be looked for in the picture.
    """
    score = overlap(old_text, new_text)
    old, new = old_text or "", new_text or ""
    missing: list[str] = []
    anchors = 0
    total = _yaml_total(data)
    if total is not None:
        for integers in (False, True):  # the form the stored reading prints
            if total in amounts_of(old, integers):
                anchors += 1
                if total not in amounts_of(new, integers):
                    missing.append(f"total {total:g} not found")
                break
    old_dates, new_dates = date_tokens(old), date_tokens(new)
    day = _yaml_date(data)
    if day is not None and any(_means(m, day) for m in old_dates.values()):
        anchors += 1
        if not any(_means(new_dates.get(t, set()), day) for t in old_dates):
            missing.append(f"date {day.isoformat()} not found")
    old_times, new_times = times_in(old), times_in(new)
    clock = _yaml_time(data)
    if clock is not None and clock in old_times:
        anchors += 1
        if clock not in new_times:
            missing.append(f"time {clock[0]:02d}:{clock[1]:02d} not found")
    if not anchors:
        missing.append("no total, date or time in the stored reading")
    extra = [t for t in new_dates if t not in old_dates]
    if old_times:  # a stored reading that missed the time line says nothing
        extra += [t for t in new_times if t not in old_times]
    if extra:
        missing.append("dates or times the original does not show")
    return SameDocument(
        same=not missing and score >= MIN_OVERLAP, overlap=score, missing=missing
    )
