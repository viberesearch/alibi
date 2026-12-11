"""United States receipt layouts for the heuristic text parser.

The generic parser reads European receipts: tax included in every price, a VAT
summary, ``Qty x price`` detail lines. A US document differs in ways that break
that reading:

- sales tax is added on top of the subtotal (``SUBTOTAL`` / ``TAX 8.875%`` /
  ``TOTAL``), and items carry a taxable flag after the price (``T``, ``F``,
  ``N``);
- weighed and multiple items print a detail row (``1.27 lb @ 0.79/lb``,
  ``2 @ 3.99``) that may or may not repeat the line total;
- savings are separate rows (``BOGO SAVINGS -3.50``), bottle deposits are lines
  of their own (``CRV DEPOSIT 0.60``);
- restaurant checks end with a suggested-tip table (``18% $6.57 20% $7.30``)
  that is neither an item nor a tip, a printed ``Tip`` row (fast food, coffee)
  or an automatic ``Gratuity included (18%)`` charge;
- hotel folios list dated charges, tax rows and a card payment that zeroes the
  balance; gas receipts print gallons and a price per gallon.

``apply_us_receipt`` replaces the generic items and totals when the document
reads as a US one (``alibi.normalizers.jurisdiction.is_us_text``) and the US
reading reconciles at least as well as the generic one. The rules and their
limits are in ``docs/MULTI_COUNTRY_RECEIPTS.md`` (United States).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from alibi.normalizers.jurisdiction import is_north_american_text, is_us_text
from alibi.normalizers.scripts import fold_mixed_script_tokens

_AMOUNT = r"\d+\.\d{2}"
_TOLERANCE = 0.02

# Tax flag printed next to an amount: T taxable, F food (untaxed), N non-taxable.
# X is Walmart's taxable mark; A, B and E are Costco's tax classes, printed
# after the amount only (before it they are part of a name: "VITAMIN E 5.00").
_FLAGS = r"(?:T|F|N|TX|FS|X)"
# Canadian bills print the taxes a line bears after it: "FP" (federal and
# provincial, Quebec), "-HST" / "*HST" (Ontario).
_POST_FLAGS = r"(?:T|F|N|TX|FS|X|A|B|E|FP|[-*]?HST)"
# A priced row: name, amount (a leading or trailing minus is a discount), and a
# tax flag on either side of the amount.
_ROW = re.compile(
    rf"^(?P<name>.*?\S)\s+(?:(?P<pre>{_FLAGS})\s+)?"
    rf"(?P<neg>-)?\$?\s?(?P<amount>{_AMOUNT})(?P<tneg>-)?"
    rf"(?:\s+(?P<post>{_POST_FLAGS}))?\s*$",
    re.IGNORECASE,
)
_TRAILING_FLAG = re.compile(rf"\s+(?P<flag>{_FLAGS})\s*$", re.IGNORECASE)
# OCR reads "lb" as "1b" or "Ib", and "/lb" as "/16" or "/1b".
_POUND = r"[l1I]bs?"
_DETAIL_BODY = (
    rf"(?P<qty>\d+(?:\.\d+)?)\s*(?P<unit>{_POUND}|oz|kg|g|gal)\b\.?\s*@\s*\$?\s?"
    rf"(?P<up>\d+(?:\.\d+)?)\s*(?:/\s*(?P<per>[l1I][b6]s?|oz|kg|g|ea|each))?"
)
# "1.27 lb @ 0.79/lb [1.00]": a weight detail row, alone on its line
_WEIGHT_DETAIL = re.compile(
    rf"^{_DETAIL_BODY}(?:\s+\$?(?P<total>{_AMOUNT}))?(?:\s+(?P<flag>{_FLAGS}))?\s*$",
    re.IGNORECASE,
)
# ... or at the end of a name ("BANANAS 1.27 lb @ 0.79/lb" before the amount)
_WEIGHT_IN_NAME = re.compile(rf"^(?P<head>.*?)\s*{_DETAIL_BODY}$", re.IGNORECASE)
# "2 @ 3.99 [7.98]"
_COUNT_DETAIL = re.compile(
    r"^(?P<qty>\d+)\s*(?:@|x)\s*\$?\s?(?P<up>\d+\.\d{2,3})\s*(?:ea\.?|each)?"
    rf"(?:\s+\$?(?P<total>{_AMOUNT}))?(?:\s+(?P<flag>{_FLAGS}))?\s*$",
    re.IGNORECASE,
)
_LEADING_COUNT = re.compile(r"^(?P<qty>\d{1,2})(?:\s*x)?\s+(?=[A-Za-z])", re.IGNORECASE)
# "Wireless Mouse 1 24.99 24.99": name, quantity, unit price, line total
_COLUMN_ROW = re.compile(
    rf"^(?P<name>.*?[A-Za-z].*?)\s+(?P<qty>\d{{1,3}})(?:\s*[x@]\s*|\s+)\$?(?P<up>{_AMOUNT})"
    rf"\s+\$?(?P<total>{_AMOUNT})\s*$"
)

_SUBTOTAL = re.compile(
    r"^(?:sub\s*-?\s*total|sous\s*-?\s*total|merchandise\s+total|net\s+sales?)\b",
    re.IGNORECASE,
)
_TAX = re.compile(
    r"^(?P<label>(?:(?:sales|state|city|county|local|total|est\.?|estimated)\s+)*"
    r"(?:taxes(?:\s*(?:&|and)\s*(?:fees|surcharges))?|tax(?:\s*[12](?![\d.]))?"
    # Canada: GST/HST/PST/QST, in Quebec TPS/TVQ, often dotted ("H.S.T.")
    r"|(?:[GHPQ]\.?\s?S\.?\s?T|T\.?\s?[PV]\.?\s?[SQ])\.?))(?:\b|(?<=\.))"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)
# A Canadian label before a word is a product or a registration ("TPS REPORT
# BINDER 3.99", "TPS: 746461334RT0001"), not a tax row.
_CA_TAX_LABEL = re.compile(
    r"^(?:[GHPQ]\.?\s?S\.?\s?T|T\.?\s?[PV]\.?\s?[SQ])\.?$", re.IGNORECASE
)
_NOT_A_TAX_ROW = re.compile(
    r"^(?:tax\s+(?:id|exempt|free|number|no\b)|taxable|non-?taxable)", re.IGNORECASE
)
_TOTAL = re.compile(
    r"^(?:(?:grand|order|invoice|sale|net)\s+)?total(?:\s+(?:due|sale|amount|"
    r"charged))?\b|^(?:balance|amount)\s+due\b|^fuel\s+(?:total|sale)\b",
    re.IGNORECASE,
)
_NOT_THE_TOTAL = re.compile(
    r"^total\s+(?:tax|savings?|discounts?|items?|number|points|tendered|"
    r"payments?|taxable|nontaxable|non-taxable|saved|before|pre-?\s?tax|purchases?|"
    r"amount\s+(?:saved|savings)|you\s+sav\w*|sav\w*)|^savings\s+total|^items?\s+total",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TIP_WORD = re.compile(
    r"^(?:(?:suggested|recommended|auto(?:matic)?|server)\s+)?"
    r"(?:tip|tips|gratuity|grat)\b"
    # a tip row is the label and its amount: "Tip Top Bread 3.00" is an item
    r"(?=\s*(?:[\d$%(:_*-]|$|(?:included|incl\.?|added|amount|line|auto\w*)\b))",
    re.IGNORECASE,
)
_SERVICE_WORD = re.compile(
    r"^(?:service\s+charge|svc\s*chg|serv\.?\s+chg|service\s+fee|"
    r"(?:large\s+)?party\s+(?:charge|gratuity)|auto\s*grat\w*)\b",
    re.IGNORECASE,
)
_INCLUDED = re.compile(r"\b(?:included|incl\.?|added|auto\w*|party)\b", re.IGNORECASE)
# "18% $6.57  20% $7.30  22% $8.03": the suggested-tip table of a check
_TIP_TABLE_CELL = re.compile(r"\d{1,2}(?:\.\d+)?\s*%\s*[=:-]?\s*\$?\s?\d+\.\d{2}")
_PERCENT_ONLY_NAME = re.compile(r"^\W*\d{1,2}(?:\.\d+)?\s*%\W*$")
_TIP_INTRO = re.compile(r"suggested|recommended|tip\s+guide|tip\s+calc", re.IGNORECASE)

_TENDER = re.compile(
    r"^(?:cash|change|visa|mc|master\s*card|mastercard|amex|american\s+express|"
    r"discover|debit|credit|card|payment|payments|tender|tendered|paid|ebt|"
    r"gift\s+card|balance|amount\s+(?:paid|tendered)|auth|approval|approved|"
    r"ref(?:erence)?\b|entry|chip|contactless|apple\s+pay|google\s+pay|snap|"
    r"food\s+stamp|pickup|drop-?off)\b",
    re.IGNORECASE,
)
_INFO_ROW = re.compile(
    r"^(?:you\s+saved|total\s+savings?|savings\s+total|total\s+discounts?|"
    r"points|rewards?|items?\s+(?:sold|purchased)|number\s+of\s+items|"
    r"total\s+items|customer\s+copy|merchant\s+copy|thank|please|visit|"
    r"returns?\b(?!.*\d\.\d{2}-?(?:\s+\w{1,2})?\s*$)|store\s*#|reg\b|trans\b|terminal|cashier|server|table|guests?|"
    r"check\s*#|order\s*#|invoice\s*#|folio|room\b|phone|tel\b|fax|www\.|"
    r"gallons|price\s*/\s*gal|pump|payments?$|ship\s+to|bill\s+to|sold\s+to)\b",
    re.IGNORECASE,
)
_DISCOUNT_WORD = re.compile(
    r"^(?:bogo|coupon|mfr|manufacturer|store\s+coupon|digital\s+coupon|promo\w*|"
    r"member(?:\s+\w+)?|club|loyalty|savings?|discount|markdown|instant\s+savings|"
    r"price\s+(?:cut|reduction|adjust\w*)|you\s+save|\d+%\s+off)\b",
    re.IGNORECASE,
)
_RETURN_WORD = re.compile(r"^(?:return(?:ed)?|refund(?:ed)?)\b", re.IGNORECASE)
_ORDER_WIDE = re.compile(
    r"\b(?:order|cart|basket|transaction|check|bill|entire|total)\b", re.IGNORECASE
)
_FEE_WORD = re.compile(
    r"^(?:[A-Z]{2}\s+)?(?:crv|bottle\s+deposit|container\s+deposit|deposit|"
    r"redemption|redemp\.?\s+val\w*|bag\s+(?:fee|charge)|"
    r"(?:delivery|shipping|handling|convenience|booking|environmental|recycling|"
    r"processing|regulatory|admin\w*)\s+(?:fee|charge)s?|"
    r"shipping(?:\s*(?:&|and)\s*handling)?|handling|surcharge|fuel\s+surcharge)\b",
    re.IGNORECASE,
)
_NOT_AN_ITEM_NAME = re.compile(
    r"\d{1,2}[:/]\d{2}|\(\d{3}\)|\d{3}[-.]\d{4}|\b[A-Z]{2},?\s+\d{5}\b|"
    r"^\d+\s+.+\b(?:st|street|ave|avenue|rd|road|blvd|boulevard|dr|drive|ln|lane|"
    r"hwy|highway|way|pkwy|ct|court|plaza)\b\.?(?:\s|,|$)",
    re.IGNORECASE,
)
_FUEL_GRADE = re.compile(
    r"^(?:regular|unleaded|premium|plus|mid-?grade|super|supreme|diesel|e85)\b",
    re.IGNORECASE,
)
_GAS_CUES = re.compile(r"gallons?\b|price\s*/\s*gal|\bpump\s*#?\s*\d", re.IGNORECASE)
_HOTEL = re.compile(r"guest\s+folio|folio\s*#|room\s+charge|room\s+rate", re.IGNORECASE)
_FOLIO_ROW = re.compile(
    rf"^(?P<date>\d{{1,2}}/\d{{1,2}}/\d{{2,4}})\s+(?P<desc>.+?)\s+"
    rf"(?P<amount>-?\$?\s?{_AMOUNT}-?)(?:\s+(?P<credit>-?\$?\s?{_AMOUNT}))?\s*$"
)
_PAYMENT_DESC = re.compile(
    r"visa|master\s*card|mastercard|\bmc\b|amex|american\s+express|discover|debit|"
    r"credit\s+card|\bcash\b|payment|\bcheck\b",
    re.IGNORECASE,
)
_HOTEL_TAX = re.compile(r"\btax(?:es)?\b|occupancy|city\s+fee", re.IGNORECASE)
_RESTAURANT = re.compile(
    r"\b(?:server|table|guests?|covers|check\s*#|tab\s*#)\b", re.IGNORECASE
)
_EMAIL_VENDOR = re.compile(
    r"\b(?:trip|ride|order|receipt|reservation|stay|delivery|purchase|payment)"
    r"\s+(?:with|from|at)\s+(?P<vendor>[A-Z][\w&' .-]{1,40}?)\s*$"
)
_RX_PREFIX = re.compile(r"^rx\s*#?\s*\d+\s+", re.IGNORECASE)
_STREET = re.compile(
    r"\b[A-Z]{2},?\s+\d{5}\b|\d+\s+\w+\s+(?:st|ave|rd|blvd|dr)\b", re.I
)


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _clean(line: str) -> str:
    """The line with currency signs dropped and spaces collapsed."""
    line = re.sub(r"\$\s*(?=\d)", "", line)
    line = re.sub(r"\s+", " ", line).strip()
    return re.sub(r"^\*{2,}\s*", "", line)  # "**** TOTAL 12.05"


def _blank_item(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "name_en": None,
        "quantity": 1,
        "unit_raw": None,
        "unit_quantity": None,
        "unit_price": None,
        "total_price": None,
        "tax_rate": None,
        "tax_type": None,
        "discount": None,
        "brand": None,
        "barcode": None,
        "category": None,
    }


def _adjustment(name: str, amount: float, subcategory: str) -> dict[str, Any]:
    """A tip, service charge, fee or deposit as a line item of the purchase."""
    item = _blank_item(name)
    item.update(
        unit_price=amount,
        total_price=amount,
        category="adjustment",
        subcategory=subcategory,
    )
    return item


def is_tip_table(line: str) -> bool:
    """A suggested-tip table row, or the line that introduces one."""
    if len(_TIP_TABLE_CELL.findall(line)) >= 2:
        return True
    if _TIP_INTRO.search(line) and (
        _TIP_TABLE_CELL.search(line) or not re.search(rf"{_AMOUNT}\s*$", line)
    ):
        return True
    return bool(_PERCENT_ONLY_NAME.match(line) or _TIP_TABLE_CELL.fullmatch(line))


def _amount_in(line: str) -> float | None:
    """The last money amount of a line."""
    found = re.findall(rf"(?<![\d.])({_AMOUNT})(?!\d)", line)
    return _num(found[-1]) if found else None


def _tax_row(line: str) -> re.Match[str] | None:
    """The tax label match of a tax row, or None. A Canadian label followed by
    a word is a product or a registration ("TPS REPORT BINDER 3.99")."""
    tax = _TAX.match(line)
    if not tax or _NOT_A_TAX_ROW.match(line):
        return None
    if _CA_TAX_LABEL.match(tax.group("label").strip()) and re.search(
        r"[^\W\d_]{2,}", tax.group("rest")
    ):
        return None
    return tax


def _is_summary(line: str) -> bool:
    """A subtotal, tax, total, tip or service row (not an item)."""
    if _NOT_THE_TOTAL.match(line):
        return True
    if _SUBTOTAL.match(line) or _TOTAL.match(line):
        return True
    if _tax_row(line):
        return True
    return bool(_TIP_WORD.match(line) or _SERVICE_WORD.match(line))


def _first_zone_end(lines: list[str]) -> int:
    """Index of the first summary row that carries an amount, or ``len(lines)``."""
    for i, raw in enumerate(lines):
        line = _clean(raw)
        if (
            line
            and not is_tip_table(line)
            and _is_summary(line)
            and (_amount_in(line) is not None or _SUBTOTAL.match(line))
        ):
            return i
    return len(lines)


def _row(line: str) -> dict[str, Any] | None:
    """The priced row ``name amount [flag]``, or None."""
    m = _ROW.match(line)
    if not m:
        return None
    name = m.group("name").strip(" .:*")
    flag = m.group("pre") or m.group("post")
    if not flag:
        trailing = _TRAILING_FLAG.search(name)
        if trailing:
            flag = trailing.group("flag")
            name = name[: trailing.start()].strip()
    amount = _num(m.group("amount"))
    if amount is None or not re.search(r"[A-Za-z]", name):
        return None
    return {
        "name": name,
        "amount": amount,
        "flag": flag.upper() if flag else None,
        "negative": bool(m.group("neg") or m.group("tneg")),
    }


def _detail(line: str) -> re.Match[str] | None:
    """A weight or count detail row (``1.27 lb @ 0.79/lb``, ``2 @ 3.99``)."""
    return _WEIGHT_DETAIL.match(line) or _COUNT_DETAIL.match(line)


def _apply_detail(item: dict[str, Any], m: re.Match[str]) -> None:
    """Quantity, weight and unit price of a detail row onto ``item``."""
    qty, up = _num(m.group("qty")), _num(m.group("up"))
    if "unit" in m.groupdict():
        unit = (m.group("unit") or "").lower()
        item["quantity"] = 1
        item["unit_quantity"] = qty
        item["unit_raw"] = "lb" if re.fullmatch(_POUND, unit, re.I) else unit
    else:
        item["quantity"] = int(qty) if qty is not None else 1
    item["unit_price"] = up
    total = _num(m.groupdict().get("total"))
    if total is not None:
        item["total_price"] = total
    elif item.get("total_price") is None and qty is not None and up is not None:
        item["total_price"] = round(qty * up, 2)
    if m.groupdict().get("flag"):
        item["_flag"] = m.group("flag").upper()
    item["_detailed"] = True


def _scan_items(lines: list[str], *, restaurant: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    pending: tuple[str, str | None] | None = None  # a name row without an amount
    for raw in lines:
        line = _clean(raw)
        if not line:
            continue
        if (
            is_tip_table(line)
            or _is_summary(line)
            or _TENDER.match(line)
            or _INFO_ROW.match(line)
        ):
            pending = None
            continue
        detail = _detail(line)
        if detail:
            if pending is not None:
                item = _blank_item(pending[0])
                if pending[1]:
                    item["_flag"] = pending[1]
                items.append(item)
                pending = None
                _apply_detail(item, detail)
            elif items and not items[-1].get("_detailed"):
                _apply_detail(items[-1], detail)
            continue
        row = _row(line)
        if row is None:
            if (
                len(re.findall(r"[A-Za-z]", line)) >= 3
                and not _NOT_AN_ITEM_NAME.search(line)
                and not line.endswith(":")
            ):
                trailing = _TRAILING_FLAG.search(line)
                pending = (
                    _TRAILING_FLAG.sub("", line),
                    trailing.group("flag").upper() if trailing else None,
                )
            else:
                pending = None
            continue
        name, amount = row["name"], row["amount"]
        weighed = _WEIGHT_IN_NAME.match(name)
        if weighed and not _DISCOUNT_WORD.match(name):
            head = weighed.group("head").strip(" -:") or (pending[0] if pending else "")
            if head:
                item = _blank_item(head)
                _apply_detail(item, weighed)
                item["total_price"] = amount
                item["_flag"] = row["flag"] or (pending[1] if pending else None)
                items.append(item)
                pending = None
                continue
        pending = None
        if row["negative"] and _RETURN_WORD.match(name):
            item = _blank_item(name)  # a returned item: a negative line of its own
            item["unit_price"] = item["total_price"] = -amount
            items.append(item)
            continue
        if row["negative"] or _DISCOUNT_WORD.match(name):
            last = items[-1] if items else None
            if last is not None and last.get("total_price") is not None:
                if _ORDER_WIDE.search(name) or (
                    amount > float(last["total_price"]) and not last.get("_detailed")
                ):
                    # A discount on the whole order, or bigger than the item above
                    # it (a counted row's total may be a misread: left to
                    # ``_repair_detail_totals``): a line of its own, so that no
                    # item turns negative.
                    discount = _adjustment(name, -amount, "discount")
                    items.append(discount)
                    continue
                last["total_price"] = round(last["total_price"] - amount, 2)
                last["discount_amount"] = round(
                    (last.get("discount_amount") or 0) + amount, 2
                )
            continue
        if _PERCENT_ONLY_NAME.match(name):
            continue
        if _FEE_WORD.match(name):
            items.append(_adjustment(name, amount, "fee"))
            continue
        columns = _COLUMN_ROW.match(f"{name} {row['amount']:.2f}")
        qty_up_total = _COLUMN_ROW.match(line)
        if qty_up_total and columns is None:
            columns = qty_up_total
        if (
            columns
            and abs(
                int(columns.group("qty")) * float(columns.group("up"))
                - float(columns.group("total"))
            )
            <= _TOLERANCE
        ):
            item = _blank_item(columns.group("name").strip())
            item["quantity"] = int(columns.group("qty"))
            item["unit_price"] = float(columns.group("up"))
            item["total_price"] = float(columns.group("total"))
            items.append(item)
            continue
        item = _blank_item(_RX_PREFIX.sub("", name))
        item["total_price"] = amount
        item["unit_price"] = amount
        if row["flag"]:
            item["_flag"] = row["flag"]
        if restaurant:
            lead = _LEADING_COUNT.match(name)
            if lead:
                qty = int(lead.group("qty"))
                item["name"] = name[lead.end() :].strip()
                if qty > 1:
                    item["quantity"] = qty
                    item["unit_price"] = round(amount / qty, 2)
        items.append(item)
    return items


def _counted_rows(items: list[dict[str, Any]]) -> bool:
    """Most rows start with a count ("1 Latte 5.25") and none has a tax flag."""
    named = [str(i["name"]) for i in items if i.get("category") != "adjustment"]
    counted = [n for n in named if _LEADING_COUNT.match(n)]
    return (
        len(named) >= 2
        and len(counted) >= 0.8 * len(named)
        and not any(i.get("_flag") for i in items)
    )


def extract_us_items(
    lines: list[str], *, restaurant: bool = False
) -> list[dict[str, Any]]:
    """The line items of a US receipt (summary, tip and tender rows excluded)."""
    end = _first_zone_end(lines)
    items = _scan_items(lines[:end], restaurant=restaurant)
    if not items:
        # Email layouts print the total first and the charges after it.
        items = _scan_items(lines, restaurant=restaurant)
    elif end < len(lines):
        # Shipping, delivery and handling follow the subtotal on an order.
        for fee in _scan_items(lines[end:], restaurant=False):
            if fee.get("subcategory") == "fee":
                items.append(fee)
    if not restaurant and _counted_rows(items):
        return extract_us_items(lines, restaurant=True)
    return items


# --- summary rows ----------------------------------------------------------


def _summary(lines: list[str]) -> dict[str, Any]:
    """Subtotal, tax (amount and rate), total and tip/service candidates."""
    out: dict[str, Any] = {
        "tips": [],
        "taxes": [],
        "seen_taxes": set(),
        "unique_taxes": [],
        "total_tax": None,
    }
    for raw in lines:
        line = _clean(raw)
        if (
            not line
            or _NOT_THE_TOTAL.match(line)
            and not line.lower().startswith("total tax")
        ):
            continue
        tax = _tax_row(line)
        if tax:
            rate = _PERCENT.search(line)
            rest = _PERCENT.sub(" ", line[tax.end("label") :])
            amount = _amount_in(rest)
            if amount is not None:
                entry = (amount, _num(rate.group(1)) if rate else None)
                label = re.sub(r"[\s.]", "", tax.group("label").lower())
                if label.startswith("totaltax"):
                    out["total_tax"] = entry
                else:
                    out["taxes"].append(entry)
                    if (label, entry) not in out["seen_taxes"]:
                        out["seen_taxes"].add((label, entry))
                        out["unique_taxes"].append(entry)
            continue
        if _SUBTOTAL.match(line):
            amount = _amount_in(line)
            if amount is not None and "subtotal" not in out:
                out["subtotal"] = amount
            continue
        if _TOTAL.match(line) and not _NOT_THE_TOTAL.match(line):
            amount = _amount_in(line)
            if amount is not None and "total" not in out:
                out["total"] = amount
                out["taxes_at_total"] = len(out["taxes"])
            elif amount is not None and _pre_tax_total(out, amount):
                # "Total $10.00 / H.S.T. $1.30 / Sale Total $11.30": the first
                # total was before tax, the one after the tax is the total.
                out.setdefault("subtotal", out["total"])
                out["total"] = amount
                out["taxes_at_total"] = len(out["taxes"])
            continue
        if is_tip_table(line):
            continue
        is_tip = _TIP_WORD.match(line)
        if is_tip or _SERVICE_WORD.match(line):
            amount = _amount_in(_PERCENT.sub(" ", line))
            if amount is not None and amount > 0:
                out["tips"].append(
                    {
                        "label": line,
                        "amount": amount,
                        "service": bool(not is_tip or _INCLUDED.search(line)),
                    }
                )
    return out


def _pre_tax_total(out: dict[str, Any], amount: float) -> bool:
    """A total line after tax rows that the first total plus those rows make."""
    since = out["taxes"][out["taxes_at_total"] :]
    if not since or amount <= 0:
        return False
    first = float(out["total"])
    return bool(abs(first + sum(a for a, _ in since) - amount) <= _TOLERANCE)


def _tax_fields(summary: dict[str, Any]) -> tuple[float | None, float | None]:
    """(tax amount, rate): the printed total tax, else the sum of the tax rows.

    A tax block printed twice (or OCR'd twice) counts once, when the subtotal
    and total show that: two checks on one bill printing the same tax each
    still add up.
    """
    if summary["total_tax"] is not None:
        amount, rate = summary["total_tax"]
        return amount, rate
    rows = summary["taxes"]
    unique = summary.get("unique_taxes") or rows
    sub, total = summary.get("subtotal"), summary.get("total")
    if len(unique) < len(rows) and sub is not None and total is not None:

        def fits(r: list[tuple[float, float | None]]) -> bool:
            return abs(float(sub) + sum(a for a, _ in r) - float(total)) <= _TOLERANCE

        if fits(unique) and not fits(rows):
            rows = unique
    if not rows:
        return None, None
    amount = round(sum(a for a, _ in rows), 2)
    rates = [r for _, r in rows]
    rate = round(sum(rates), 4) if all(r is not None for r in rates) else None
    return amount, rate


def _service_item(label: str, amount: float) -> dict[str, Any]:
    name = re.sub(r"\s*\$?\d+\.\d{2}\s*$", "", label).strip(" :") or "Service charge"
    item = _adjustment(name, amount, "service")
    item["name_en"] = "Service charge"
    return item


def _tip_item(amount: float) -> dict[str, Any]:
    item = _adjustment("Tip", amount, "tip")
    item["name_en"] = "Tip"
    return item


def _items_sum(items: list[dict[str, Any]]) -> float:
    return round(sum(float(i.get("total_price") or 0) for i in items), 2)


# --- special layouts -------------------------------------------------------


def _hotel(lines: list[str]) -> dict[str, Any] | None:
    """Items, tax, total and date of a hotel folio, or None when not a folio."""
    if not _HOTEL.search("\n".join(lines)):
        return None
    items: list[dict[str, Any]] = []
    tax = 0.0
    charged = 0.0
    paid: float | None = None
    paid_date: date | None = None
    for raw in lines:
        m = _FOLIO_ROW.match(_clean(raw))
        if not m:
            continue
        desc = m.group("desc").strip()
        amount = _num(re.sub(r"[^\d.]", "", m.group("amount")))
        if amount is None:
            continue
        if _PAYMENT_DESC.search(desc):
            paid = round((paid or 0) + amount, 2)
            paid_date = _us_date(m.group("date")) or paid_date
            continue
        charged += amount
        if _HOTEL_TAX.search(desc):
            tax += amount
        else:
            item = _blank_item(desc)
            item["unit_price"] = item["total_price"] = amount
            items.append(item)
    if not items:
        return None
    total = paid if paid is not None else round(charged, 2)
    out: dict[str, Any] = {"items": items, "total": total}
    if tax:
        out["tax"] = round(tax, 2)
    text = "\n".join(lines)
    departure = re.search(
        r"(?:departure|check[- ]?out|depart)\s*(?:date)?\s*:?\s*"
        r"(\d{1,2}/\d{1,2}/\d{2,4})",
        text,
        re.IGNORECASE,
    )
    out["date"] = (_us_date(departure.group(1)) if departure else None) or paid_date
    return out


def _us_date(text: str) -> date | None:
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", text.strip())
    if not m:
        return None
    year = int(m.group(3))
    year = year + 2000 if year < 100 else year
    try:
        return date(year, int(m.group(1)), int(m.group(2)))
    except ValueError:
        return None


def _gas(lines: list[str]) -> dict[str, Any] | None:
    """The fuel item of a gas receipt (gallons, price per gallon, total)."""
    text = "\n".join(lines)
    if len(_GAS_CUES.findall(text)) < 2:
        return None
    gallons = re.search(r"gallons?\s*:?\s*(\d+\.\d{2,3})", text, re.IGNORECASE)
    price = re.search(
        r"price\s*/\s*gal\w*\s*:?\s*\$?\s?(\d+\.\d{2,4})", text, re.IGNORECASE
    )
    total = re.search(
        r"(?:fuel\s+(?:total|sale)|total)\s*:?\s*\$?\s?(\d+\.\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if not (gallons and total):
        return None
    grade = None
    for raw in lines:
        line = _clean(raw)
        if _FUEL_GRADE.match(line) and not _row(line):
            grade = line.title()
            break
    item = _blank_item(grade or "Fuel")
    item["quantity"] = 1
    item["unit_raw"] = "gal"
    item["unit_quantity"] = float(gallons.group(1))
    item["unit_price"] = float(price.group(1)) if price else None
    item["total_price"] = float(total.group(1))
    return {"items": [item], "total": float(total.group(1))}


# --- OCR repairs -----------------------------------------------------------

_SHORT_AMOUNT = re.compile(r"^(?P<head>.*[A-Za-z].*\s-?\$?\d+\.\d)$")


def _repair_lines(lines: list[str]) -> list[str]:
    """Lines with look-alike letters folded and one-decimal amounts padded.

    A mixed-script word ("Occupancy T\u0430x", Cyrillic \u0430) is folded to Latin. OCR also
    drops a trailing zero ("98.0", "-3.5"): padded back to two decimals, but only
    on a receipt whose other amounts print two (so a weight is never padded).
    """
    folded = fold_mixed_script_tokens("\n".join(lines)).split("\n")
    whole = sum(
        1 for line in folded if re.search(rf"\s-?\$?{_AMOUNT}-?(?:\s\w{{1,2}})?$", line)
    )
    if whole < 2:
        return folded
    return [
        _SHORT_AMOUNT.sub(lambda m: m.group("head") + "0", line.rstrip())
        for line in folded
    ]


# --- entry point -----------------------------------------------------------


def apply_us_receipt(raw_text: str, lines: list[str], data: dict[str, Any]) -> bool:
    """Replace generic items and totals with the US reading. True when applied.

    Canadian receipts share the layout (dollar rows, sales taxes added on top
    of the subtotal) and are read the same way; only US dates are month-first.
    """
    if not is_north_american_text(raw_text):
        return False
    us = is_us_text(raw_text)
    lines = _repair_lines(lines)
    summary = _summary(lines)
    tax, rate = _tax_fields(summary)
    restaurant = bool(_RESTAURANT.search(raw_text))
    special = _hotel(lines) or _gas(lines)
    if special:
        items = special["items"]
        if special.get("tax") is not None:
            tax = special["tax"]
        if special.get("total") is not None:
            summary["total"] = special["total"]
        if special.get("date") and us:
            data["date"] = special["date"].isoformat()
    else:
        items = extract_us_items(lines, restaurant=restaurant)
    total = summary.get("total")
    if total is None:
        total = data.get("total")
    subtotal = summary.get("subtotal")

    # Tip and service rows join the items only when they make the total add up
    # (a suggested tip never does), or, with no total, when they say "included".
    base = _items_sum(items)
    extras: list[dict[str, Any]] = []
    candidates = summary["tips"]
    if candidates:
        trial = [
            (
                _service_item(c["label"], c["amount"])
                if c["service"]
                else _tip_item(c["amount"])
            )
            for c in candidates
        ]
        if total is not None:
            fits = abs(
                base + sum(float(t["total_price"]) for t in trial) + (tax or 0) - total
            )
            without = abs(base + (tax or 0) - total)
            if fits <= _TOLERANCE and without > _TOLERANCE:
                extras = trial
        else:
            extras = [t for t, c in zip(trial, candidates) if c["service"]]
    generic = [
        i
        for i in data.get("line_items") or []
        if isinstance(i, dict) and not _is_summary(_clean(str(i.get("name") or "")))
    ]
    targets = [subtotal] if subtotal is not None else []
    if total is not None:
        extra_sum = sum(float(e["total_price"]) for e in extras)
        targets.append(round(total - (tax or 0) - extra_sum, 2))

    def gap(rows: list[dict[str, Any]]) -> float:
        return min((abs(_items_sum(rows) - t) for t in targets), default=0.0)

    us_gap, generic_gap = gap(items), gap(generic)
    if items and us_gap > _TOLERANCE and targets:
        _repair_detail_totals(items, targets)
        us_gap = gap(items)
    if items and (us_gap <= _TOLERANCE or us_gap <= generic_gap or special):
        _settle_flags(items, rate)
        data["line_items"] = items + extras
    else:
        for item in generic:
            item.pop("_flag", None)
        return False

    if subtotal is not None:
        data["subtotal"] = subtotal
    if tax is not None:
        data["tax"] = tax
        data["tax_type"] = "sales_tax"
        if rate is not None:
            data["tax_rate"] = rate
    if total is not None:
        data["total"] = total
    _clean_header(data)
    return True


def _repair_detail_totals(items: list[dict[str, Any]], targets: list[float]) -> None:
    """Take ``quantity x unit price`` for one line whose printed total is a misread.

    OCR turns "7.00" into "1.00" on a "2 @ 3.50" row. When exactly one counted
    or weighed line has a total that differs from its quantity x unit price,
    and swapping it in makes the items add up to a printed target, it is fixed.
    """
    candidates: list[tuple[dict[str, Any], float]] = []
    for item in items:
        up, total = item.get("unit_price"), item.get("total_price")
        if up is None or total is None or not item.get("_detailed"):
            continue
        count = item.get("unit_quantity") or item.get("quantity") or 1
        expected = round(
            float(count) * float(up) - float(item.get("discount_amount") or 0), 2
        )
        if abs(expected - float(total)) > _TOLERANCE:
            candidates.append((item, expected))
    if len(candidates) != 1:
        return
    item, expected = candidates[0]
    shift = expected - float(item["total_price"])
    current = _items_sum(items)
    if any(abs(current + shift - t) <= _TOLERANCE for t in targets):
        item["total_price"] = expected


def _settle_flags(items: list[dict[str, Any]], rate: float | None) -> None:
    """Turn ``T`` / ``F`` / ``N`` flags into a tax type and rate, then drop them."""
    flags = {i.get("_flag") for i in items}
    taxed = "T" in flags or "TX" in flags or "X" in flags
    for item in items:
        flag = item.pop("_flag", None)
        item.pop("_detailed", None)
        if flag in ("T", "TX", "X"):
            item["tax_type"] = "sales_tax"
            if rate is not None:
                item["tax_rate"] = rate
        elif flag in ("F", "N", "FS") and taxed:
            item["tax_type"] = "exempt"
            item["tax_rate"] = 0


def _clean_header(data: dict[str, Any]) -> None:
    """Vendor and address of an e-mail style receipt ("Your trip with RideCo")."""
    vendor = str(data.get("vendor") or data.get("issuer") or "")
    m = _EMAIL_VENDOR.search(vendor)
    key = "vendor" if "vendor" in data else "issuer"
    if m:
        data[key] = m.group("vendor").strip()
    address_key = "vendor_address" if key == "vendor" else "issuer_address"
    address = str(data.get(address_key) or "")
    if address and not _STREET.search(address):
        data.pop(address_key, None)


def us_tax_rate(raw_text: str) -> float | None:
    """The sales-tax rate printed on a US receipt (None: no rate, or several)."""
    return _tax_fields(_summary(raw_text.split("\n")))[1]
