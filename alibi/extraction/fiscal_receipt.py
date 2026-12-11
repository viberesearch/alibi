"""Item and vendor layouts of Russian / Kazakh fiscal (cash-register) receipts.

Receipts printed by RU (54-FZ) and KZ online cash registers share a small set
of item layouts that the generic line parser mis-reads: the item name sits on
its own line and the amounts on the next, so names shift by one item and
VAT / discount lines become items. Layouts handled (name line(s) first):

* ``1.000 x 180.50 =180.50``            qty x price = total (cafes, ATOL)
* ``169.99*1 ШТ 169.99``                price * qty unit total (Perekrestok;
  an ``НДС 22% 169.99`` line may sit between name and amounts)
* ``129.99 129.99 0.744КГ 96.71``       price, discounted price, qty, total
  (Magnit)
* ``Name 390.00 *1 шт. =390.00``        name and amounts on one line (ATOL,
  restaurants); the total may follow on the next line as ``=441.00`` (KZ)

Variants normalized first: a unit between qty and ``x`` (``1 шт. Х 750.00``),
``≡`` for ``=``, a whole-number total (``=500``), and trailing ``_НДС 22%``,
``Р`` / ``руб`` or a stray ``(`` after the total.

The vendor of these receipts is printed in the footer: a legal entity line
(ООО / АО / ИП / ТОО ...) and usually a trade name after "Место расчетов".
"""

from __future__ import annotations

import re
from typing import Any

_MONEY = r"\d[\d ]*[.,]\d{1,2}"
_QTY = r"\d+(?:[.,]\d{1,3})?"
# Latin look-alikes of шт / кг ("шT", "WT", "kг", "KГ") come from OCR.
_UNIT = r"(?:[шwu][тt]|[кk]г|гр|г|л|мл|уп|ед|порц)\.?"
_UNIT_LOOKALIKES = str.maketrans("wutk", "шштк")

_AMOUNT_LINES = (
    # 1.000 x 180.50 =180.50
    re.compile(
        rf"^(?P<qty>{_QTY})\s*(?P<unit>{_UNIT})?\s*[xх×*]\s*(?P<price>{_MONEY})"
        rf"\s*=\s*(?P<total>{_MONEY})$",
        re.IGNORECASE,
    ),
    # 169.99*1 ШТ 169.99   |   1359.00*1.448 КГ 1967.83
    re.compile(
        rf"^(?P<price>{_MONEY})\s*[*xх×]\s*(?P<qty>{_QTY})\.?\s*(?P<unit>{_UNIT})?"
        rf"\s*=?\s*(?P<total>{_MONEY})$",
        re.IGNORECASE,
    ),
    # 129.99 129.99 0.744КГ 96.71
    re.compile(
        rf"^(?P<price>{_MONEY})\s+(?P<disc>{_MONEY})\s+(?P<qty>{_QTY})\s*"
        rf"(?P<unit>{_UNIT})\s+(?P<total>{_MONEY})$",
        re.IGNORECASE,
    ),
)
# The same Magnit row as OCR reads it: the qty / unit column garbled
# ("1.146K", "0.200KT", "10T", "IWI -" for "1ШТ") or lost ("114.99 114.99
# 114.99"). The qty is trusted only when discounted price x qty gives the
# total; otherwise the row must be a single piece (discounted price = total).
_PRICE_DISC_TOTAL = re.compile(
    r"^(?P<price>\d+[.,]\d{2})\s+(?P<disc>\d+[.,]\d{2})\s+"
    r"(?:(?P<mid>\S+(?:\s+\S+)?)\s+)?(?P<total>\d+[.,]\d{2})$"
)
# ... and with the qty and total columns lost: "124.99 124.99" (price, then the
# discounted price, taken as one piece).
_PRICE_DISC = re.compile(r"^(?P<price>\d+[.,]\d{2})\s+(?P<disc>\d+[.,]\d{2})$")
_MID_QTY = re.compile(r"^(?P<qty>\d+(?:[.,]\d{1,3})?)(?P<unit>[^\W\d_]{0,3})\.?$")
_MONEY_TOKEN = re.compile(r"\d+[.,]\d{2}")
# Name 390.00 *1 шт. =390.00   |   Name 2900.0 *1 =   (total on next line)
_INLINE = re.compile(
    rf"^(?P<name>.*?(?:\S(?=\s)|[^\d\s,]))\s*(?P<price>\d+[.,]\d{{1,2}})\s*\*\s*(?P<qty>{_QTY})"
    rf"\s*(?P<unit>{_UNIT})?\s*(?:=\s*(?P<total>{_MONEY})?)?$",
    re.IGNORECASE,
)
_NEXT_TOTAL = re.compile(rf"^=?\s*(?P<total>{_MONEY})$")
# Name *1 = 129.99 with the unit price on the next line (Vision splits a row
# whose price column sits lower than the name on a curled receipt).
_INLINE_NO_PRICE = re.compile(
    rf"^(?P<name>.*?[^\W\d_].*?[^\d\s.,*=])\s*\*\s*(?P<qty>{_QTY})"
    rf"\s*(?P<unit>{_UNIT})?\s*=\s*(?P<total>{_MONEY})$",
    re.IGNORECASE,
)
_BARE_MONEY = re.compile(rf"^(?P<money>{_MONEY})$")
# Columns printed before "price*qty total" on one row: the VAT label and rate
# of the item's VAT line when OCR merged it in ("НДС 22% 164.99 164.99*1 ШТ
# 164.99", label often misread: "НПС", "HIC"), and the price before discount
# and the discount ("59.99 3.00 56.99*1 56.99").
# НДС as OCR reads it: "НДС", "НПС", "HIC", "HДC" (not a word such as "Сыр")
_VAT_LABEL = re.compile(r"^[нhn][^\W\d_]{1,3}:?$", re.IGNORECASE)
# Footer labels whose figures can sit on the next row as a bare pair of
# amounts (payment, bonuses, VAT share); never an item name on the relaxed
# Magnit / prefixed paths.
_FOOTER_LABEL = re.compile(
    r"^(?:скидк|бонус|балл|банковск|карт[аыо]|оплач|начисл|списан|электрон"
    r"|в\s*т\.?\s*ч|н[дa]с\b)",
    re.IGNORECASE,
)
_VAT_RATE = re.compile(r"^\d{1,2}\s*%$")
_NUMBER_TOKEN = re.compile(r"^[^\W\d_]?[\d.,]*\d[\d.,]*$")

# Register-specific decorations around the amounts, removed before matching.
_TRAILING_VAT = re.compile(r"(?<=\d)[_\s]+НДС\s*\d{1,2}\s*%\s*$", re.IGNORECASE)
_TRAILING_CURRENCY = re.compile(r"(?<=\d)\s*(?:р\.?|руб\.?|₽|\()\s*$", re.IGNORECASE)
_MARK_BEFORE_TOTAL = re.compile(r"\s+\d*\s*\[[^\]]*\]\s*(?==)")
_WHOLE_TOTAL = re.compile(r"=\s*(\d+)$")


def _normalize(line: str) -> str:
    line = line.strip().replace("≡", "=")
    line = _TRAILING_VAT.sub("", line)
    line = _TRAILING_CURRENCY.sub("", line)
    line = _MARK_BEFORE_TOTAL.sub(" ", line)
    return _WHOLE_TOTAL.sub(r"=\1.00", line)


# Lines that belong to the previous / next item but are not its name.
_ATTRIBUTE = re.compile(
    r"^(?:н[дa]с\b|ндс\s|ккс/ндс|без\s+ндс|ntn\s*:|нтин|gtin|\[[^\]]*\]$"
    r"|скидка\s*[:=]|цена\s*[:=]|=|код\s+товара|штрихкод|признак|маркир"
    # 54-FZ per-item attributes: the VAT line as OCR reads it ("НАС не
    # облагается") and the payment-method / subject-of-payment line, whole
    # line only ("Платёж за услугу" is a name).
    r"|н[аa]с\s+не\s+облагается"
    r"|(?:оплата\s+кредита|плате[жz%]|полный\s+расч[её]т|предоплата(?:\s*\d+\s*%)?"
    r"|аванс)\s*$)",
    re.IGNORECASE,
)
# Lines that end the item list.
_STOP = re.compile(
    r"^(?:итог|итого|всего|подытог|общая\s+стоимость|сумма\b|безналичн|наличн"
    r"|к\s+оплате|оплата(?!\s+кредита\s*$)|скидка\s+по\s+карте|карта\s*№"
    r"|баланс\s+бонус|получено|сдача|ндс\s+итого)",
    re.IGNORECASE,
)
# "1,000 x 690,00" with the total on the next row ("=690,00" or a bare amount).
_SPLIT_QTY_PRICE = re.compile(
    rf"^(?P<qty>{_QTY})\s*(?P<unit>{_UNIT})?\s*[xх×*]\s*(?P<price>{_MONEY})$",
    re.IGNORECASE,
)

_FISCAL_MARKERS = re.compile(
    r"(?<!\w)(?:ККТ|ФН|ФД|ФП|ФПД|ИНН|БИН|БСН|ЗНМ|РНМ|КАССОВЫЙ\s+ЧЕК|ФИСКАЛЬН"
    r"|ИТОГ|ПРИХОД|СМЕНА)(?!\w)",
    re.IGNORECASE,
)
_CYRILLIC = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")

_LEGAL_ENTITY = re.compile(
    r"^(?:ООО|ОАО|ЗАО|ПАО|АО|ИП|ТОО|ЧУ|НКО|АНО|МУП|ГУП|ФГУП"
    r"|ОБЩЕСТВО\s+С\s+ОГРАНИЧЕННОЙ\s+ОТВЕТСТВЕННОСТЬЮ|АКЦИОНЕРНОЕ\s+ОБЩЕСТВО"
    r"|ИНДИВИДУАЛЬНЫЙ\s+ПРЕДПРИНИМАТЕЛЬ)(?:\s|[\"«])",
    re.IGNORECASE,
)
_LEGAL_FORMS = (
    ("ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ", "ООО"),
    ("АКЦИОНЕРНОЕ ОБЩЕСТВО", "АО"),
    ("ИНДИВИДУАЛЬНЫЙ ПРЕДПРИНИМАТЕЛЬ", "ИП"),
)
_PLACE = re.compile(r"^место\s+расч[её]тов\s*:?\s*(?P<rest>.*)$", re.IGNORECASE)
_TAX_ID = re.compile(
    r"(?<!\w)(?:ИНН|БИН|БСН|ИИН)(?:\s*/\s*[А-ЯA-Z]{2,4})?\s*:?\s*(?P<id>\d{10,12})(?!\d)"
)
# Words of an item-table column header ("Цена до скидки Скидка Цена Кол-во Итого").
_COLUMN_WORDS = re.compile(
    r"(?<!\w)(?:цена|скидк\w*|кол-?во|количество|сумма|итого|стоимость)(?!\w)",
    re.IGNORECASE,
)
_DATE_TIME = re.compile(r"\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4}|\d{1,2}:\d{2}")


def _num(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value.replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def is_cyrillic_fiscal(raw_text: str) -> bool:
    """True for a Cyrillic receipt from a RU/KZ-style cash register."""
    letters = _CYRILLIC.findall(raw_text)
    return len(letters) >= 20 and len(_FISCAL_MARKERS.findall(raw_text)) >= 2


def _damaged_total(total: str | None, price: float | None, qty: float) -> bool:
    """True when ``total`` is price x qty as OCR damaged it.

    Two damages are recognised, both only where the rest of the digits agree
    with the product: the last decimal digit of a faint right-column amount
    lost ("= 159.9" for 159.99), and a leading digit read as 0 ("022.87" for
    122.87; no register prints a leading zero). Any other disagreement is
    kept as printed.
    """
    if total is None or price is None:
        return False
    digits = total.replace(" ", "").replace(",", ".")
    product = f"{price * qty:.2f}"
    if re.fullmatch(r"\d+\.\d", digits):
        return product.startswith(digits) and product != digits + "0"
    if re.fullmatch(r"0\d+\.\d{2}", digits):
        return len(product) == len(digits) and product[1:] == digits[1:]
    return False


def _item(
    name: str, qty: str | None, price: str | None, total: str | None, unit: str | None
) -> dict[str, Any] | None:
    name = re.sub(r"\s+", " ", name).strip(" .:-*")
    q = _num(qty) or 1.0
    p = _num(price)
    t = _num(total)
    if p is not None and (t is None or _damaged_total(total, p, q)):
        t = round(p * q, 2)
    if not name or t is None:
        return None
    unit_raw = (unit or "").rstrip(".").lower().translate(_UNIT_LOOKALIKES) or None
    return {
        "name": name,
        "quantity": int(q) if q == int(q) and unit_raw not in ("кг", "л") else q,
        "unit_raw": unit_raw,
        "unit_price": p if p is not None else t,
        "total_price": t,
    }


def _match_amounts(line: str) -> re.Match[str] | None:
    return next((p.match(line) for p in _AMOUNT_LINES if p.match(line)), None)


def _price_disc_total_item(name: str, m: re.Match[str]) -> dict[str, Any] | None:
    """Item from a garbled Magnit ``price disc [qty unit] total`` row."""
    disc, total = _num(m.group("disc")), _num(m.group("total"))
    if disc is None or total is None or disc <= 0:
        return None
    mid = (m.group("mid") or "").split()
    if any(_MONEY_TOKEN.fullmatch(t) for t in mid):
        return None
    qm = _MID_QTY.match(mid[0]) if mid else None
    qty = _num(qm.group("qty")) if qm else None
    # "0.200KT", "1.146K": kg; other garbled units stay unknown
    unit = "кг" if qm and re.match(r"[кk]", qm.group("unit"), re.I) else None
    if qm and qty and abs(disc * qty - total) <= 0.01:
        return _item(name, qm.group("qty"), m.group("disc"), m.group("total"), unit)
    if qm and qty and qty != int(qty) and _damaged_total(m.group("total"), disc, qty):
        return _item(name, qm.group("qty"), m.group("disc"), None, unit)
    if abs(disc - total) <= 0.01:
        return _item(name, "1", m.group("disc"), m.group("total"), None)
    return None


def _match_prefixed_amounts(line: str) -> re.Match[str] | None:
    """Match a ``price*qty`` amounts layout after leading VAT / price columns.

    The dropped prefix may hold a VAT label and rate, then at most two number
    tokens; the rest must be a complete ``price * qty [unit] total`` line.
    """
    tokens = line.split()
    start = 0
    if len(tokens) > 2 and _VAT_LABEL.match(tokens[0]) and _VAT_RATE.match(tokens[1]):
        start = 2
    for k in range(start, min(start + 3, len(tokens))):
        if k == 0 or not all(_NUMBER_TOKEN.match(t) for t in tokens[start:k]):
            continue
        rest = " ".join(tokens[k:])
        m = _AMOUNT_LINES[1].match(rest)
        # a price spread over several tokens ("169 99 169.99") is a misread
        if m and " " not in m.group("price"):
            return m
    return None


_STAR_AMOUNT = re.compile(r"\d[.,]\d{1,2}\s*[*xх×]")


def _row_continues_item(line: str) -> bool:
    """True when ``line`` carries the rest of the item above (split row).

    An amounts row (plain or after VAT / price columns), the item's VAT line,
    or a ``price*`` row cut short.
    """
    return bool(
        _match_amounts(line)
        or _match_prefixed_amounts(line)
        or re.match(r"^н[дa]с\b", line, re.IGNORECASE)
        or _STAR_AMOUNT.search(line)
    )


def _price_from_next_line(
    stripped: list[str], i: int, total: str, qty: str
) -> str | None:
    """Unit price printed alone on line ``i``, when it fits ``total``."""
    if i >= len(stripped):
        return None
    m = _BARE_MONEY.match(stripped[i])
    if not m:
        return None
    price, q, t = _num(m.group("money")), _num(qty) or 1.0, _num(total)
    if price is None or t is None:
        return None
    if abs(price * q - t) <= 0.01 or _damaged_total(total, price, q):
        return m.group("money")
    return None


def _join_split_totals(stripped: list[str]) -> list[str]:
    """Join ``qty x price`` with the total printed alone on the next row.

    ``=690,00`` always joins; a bare amount joins only when it equals
    ``qty * price`` (Apple Vision drops the ``=``), so the next item's price
    is never taken for a total.
    """
    out: list[str] = []
    i = 0
    while i < len(stripped):
        line = stripped[i]
        nxt = stripped[i + 1] if i + 1 < len(stripped) else ""
        m = _SPLIT_QTY_PRICE.match(line)
        t = _NEXT_TOTAL.match(nxt) if m else None
        if m and t:
            qty, price, total = _num(m["qty"]), _num(m["price"]), _num(t["total"])
            if nxt.startswith("=") or (
                qty and price and total and abs(qty * price - total) <= 0.01
            ):
                out.append(f"{line} ={t['total']}")
                i += 2
                continue
        out.append(line)
        i += 1
    return out


def extract_fiscal_items(lines: list[str]) -> list[dict[str, Any]]:
    """Items of a RU/KZ fiscal receipt; empty when no known layout is found."""
    items: list[dict[str, Any]] = []
    pending: list[str] = []  # candidate name lines since the last item
    i = 0
    stripped = _join_split_totals([_normalize(ln) for ln in lines])
    # The relaxed Magnit rows are read only on a receipt that prints the
    # Magnit layout cleanly at least once: elsewhere a bare pair of amounts
    # is a bonus, payment or VAT figure under its label, not an item.
    magnit = any(_AMOUNT_LINES[2].match(ln) for ln in stripped)
    while i < len(stripped):
        line = stripped[i]
        i += 1
        if not line:
            continue
        if items and _STOP.match(line):
            break
        m = _match_amounts(line)
        prefixed = False
        if m is None and not _INLINE.match(line):
            m = _match_prefixed_amounts(line)
            prefixed = m is not None
        relaxed = m is None and magnit
        names = [ln for ln in pending if not _ATTRIBUTE.match(ln)]
        # the relaxed and prefixed paths never take a footer label as a name
        item_name = names[-1] if names else None
        if item_name and (relaxed or prefixed) and _FOOTER_LABEL.match(item_name):
            item_name = None
        if relaxed and (pdt := _PRICE_DISC_TOTAL.match(line)):
            it = _price_disc_total_item(item_name, pdt) if item_name else None
            if it:
                items.append(it)
                pending = []
                continue
        following = stripped[i] if i < len(stripped) else ""
        pd = _PRICE_DISC.match(line) if relaxed else None
        if pd:
            # A row split after the discount column: "59.99 3.00" then
            # "56.99*1 56.99", or "129.99 129.99" then "0.744КГ 96.71".
            joined = f"{line} {following}"
            jm = _match_amounts(joined) or _match_prefixed_amounts(joined)
            if jm and item_name:
                it = _item(
                    item_name,
                    jm.group("qty"),
                    jm.group("price"),
                    jm.group("total"),
                    jm.groupdict().get("unit"),
                )
                if it:
                    items.append(it)
                    pending = []
                    i += 1
                    continue
            if _row_continues_item(following):
                continue  # the amounts follow; the pair is not a name
            price, disc = _num(pd.group("price")), _num(pd.group("disc"))
            it = None
            if item_name and price and disc and 0 < disc <= price:
                it = _item(item_name, "1", pd.group("disc"), pd.group("disc"), None)
            if it:
                items.append(it)
                pending = []
                continue
        if m and prefixed and item_name is None:
            pending = []
            continue
        if m:
            if names:
                it = _item(
                    names[-1],
                    m.group("qty"),
                    m.group("price"),
                    m.group("total"),
                    m.groupdict().get("unit"),
                )
                if it:
                    items.append(it)
            pending = []
            continue
        m = _INLINE.match(line)
        if m and not _ATTRIBUTE.match(line):
            total = m.group("total")
            if total is None and i < len(stripped):
                nxt = _NEXT_TOTAL.match(stripped[i])
                if nxt:
                    total = nxt.group("total")
                    i += 1
            name = m.group("name")
            # "-сосновый лес 0.00 *1" is a free modifier of the previous dish
            if not (name.lstrip().startswith("-") and (_num(total) or 0) == 0):
                it = _item(
                    name, m.group("qty"), m.group("price"), total, m.group("unit")
                )
                if it:
                    items.append(it)
            pending = []
            continue
        m = _INLINE_NO_PRICE.match(line)
        if m and not _ATTRIBUTE.match(line):
            total, qty = m.group("total"), m.group("qty")
            # Only with the unit price on the next row: "Карта *4321 = 78.98"
            # or "Скидка *1 = 10.00" have the same shape without one.
            unit_price = _price_from_next_line(stripped, i, total, qty)
            if unit_price is not None:
                i += 1
                it = _item(m.group("name"), qty, unit_price, total, m.group("unit"))
                if it:
                    items.append(it)
                pending = []
                continue
        pending.append(line)
    return items


def _clean_legal(line: str) -> str:
    name = line.strip()
    for long, short in _LEGAL_FORMS:
        if name.upper().startswith(long):
            name = short + name[len(long) :]
    # Address often follows on the same line: 'АО "Тандер" 125414, Москва ...'
    name = re.split(r"\s+\d{6}\b|,\s", name, maxsplit=1)[0]
    return name.strip(" ,")


def extract_fiscal_vendor(lines: list[str]) -> dict[str, str]:
    """Trade name, legal entity and tax id from a RU/KZ receipt footer."""
    out: dict[str, str] = {}
    stripped = [ln.strip() for ln in lines if ln.strip()]
    for idx, line in enumerate(stripped):
        if "vendor_legal_name" not in out and _LEGAL_ENTITY.match(line):
            out["vendor_legal_name"] = _clean_legal(line)
        if "vendor_tax_id" not in out:
            m = _TAX_ID.search(line)
            if m:
                out["vendor_tax_id"] = m.group("id")
        pm = _PLACE.match(line)
        if pm and "trade_name" not in out:
            rest = _DATE_TIME.sub("", pm.group("rest")).strip(" :,")
            if not rest and idx + 1 < len(stripped):
                nxt = stripped[idx + 1]
                if not _DATE_TIME.search(nxt) and not _TAX_ID.search(nxt):
                    rest = nxt
            rest = re.sub(r"^(?:магазин|ресторан|кафе)\s+", "", rest, flags=re.I)
            # "В309. Универсам 76" is a store code, not a trade name
            if (
                rest
                and re.search(r"[^\W\d_]{3}", rest)
                and not re.search(r"\d{2}", rest)
            ):
                out["trade_name"] = rest.strip(' "«»')
    return out


def _price(item: dict[str, Any], key: str = "total_price") -> float:
    try:
        return float(item.get(key) or 0)
    except TypeError, ValueError:
        return 0.0


def apply_fiscal_receipt(raw_text: str, lines: list[str], data: dict[str, Any]) -> bool:
    """Replace generic-parser items / vendor for a RU/KZ fiscal receipt.

    Items are replaced when the fiscal layouts yield at least two items, or one
    item whose total equals the receipt total. Returns True when applied.
    """
    if not is_cyrillic_fiscal(raw_text):
        return False
    items = extract_fiscal_items(lines)
    total = data.get("total")
    sums_to_total = (
        isinstance(total, (int, float))
        and items
        and abs(sum(i["total_price"] for i in items) - total) <= 0.02
    )
    applied = False
    generic = data.get("line_items") or []
    if len(items) >= 2 and isinstance(total, (int, float)) and total and generic:
        # Two or more fiscal items do not replace generic items that add up
        # to the printed total when they do not. A generic list that merely
        # lands nearer the total (junk rows, a photo fragment) is not proof:
        # the fiscal layouts are the stricter parse.
        discount = abs(_price(data, "discount"))
        tol = max(0.02, 0.005 * total)

        def _reconciles(rows: list[dict[str, Any]]) -> bool:
            gap = sum(_price(i) for i in rows) - total
            return min(abs(gap), abs(gap - discount)) <= tol

        if _reconciles(generic) and not _reconciles(items):
            items = []
    if len(items) >= 2 or sums_to_total:
        template = generic[0] if generic else {}
        data["line_items"] = [
            {**{k: None for k in template}, **it, "name_en": None} for it in items
        ]
        applied = True

    vendor = extract_fiscal_vendor(lines)
    if vendor.get("vendor_legal_name"):
        data["vendor_legal_name"] = vendor["vendor_legal_name"]
    if vendor.get("vendor_tax_id") and not data.get("vendor_tax_id"):
        data["vendor_tax_id"] = vendor["vendor_tax_id"]
    if vendor.get("vendor_tax_id") and not data.get("vendor_vat"):
        data["vendor_vat"] = vendor["vendor_tax_id"]
    current = (data.get("vendor") or "").strip()
    item_names = {i["name"] for i in data.get("line_items") or []}
    header_is_bad = (
        not current
        or current in item_names
        or any(current in n or n in current for n in item_names if len(n) > 5)
        or not re.search(r"[^\W\d_]{3}", current)
        or len(_COLUMN_WORDS.findall(current)) >= 2
    )
    replacement = vendor.get("trade_name") or vendor.get("vendor_legal_name")
    if replacement and (header_is_bad or vendor.get("trade_name")):
        data["vendor"] = replacement
        applied = True
    return applied
