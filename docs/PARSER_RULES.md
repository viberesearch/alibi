# Text parser rules

The heuristic parser (`alibi/extraction/text_parser.py`, Stage 2) turns OCR text into
structured fields in about 2 ms. This page lists the rules that are easy to get wrong
and where they live. Layouts for Russian and Kazakh fiscal receipts are in
[MULTI_COUNTRY_RECEIPTS.md](MULTI_COUNTRY_RECEIPTS.md); the OCR engines are in
[APPLE_VISION_OCR.md](APPLE_VISION_OCR.md).

## Amounts

`parse_ocr_text` first rewrites grouped amounts to plain digits (`_group_amounts`), so
every later regex reads one decimal separator:

| Printed | Read as | Rule |
|---------|---------|------|
| `1.330,00`, `1,234.56` | 1330.00, 1234.56 | Always: the group and decimal separators differ |
| `1 500,00`, `12 345,67` | 1500.00, 12345.67 | Only on Cyrillic text or RUB/KZT/UAH/BYN; one space group deep (`8 800 555,35` is left alone) |

A space group whose first part has one or two digits can also be a quantity followed by
a price (`Молоко 3 250,00`). Those rows are tried both ways
(`_resolve_grouped_receipt`): the reading whose items add up to the printed total wins,
and with no total the grouped reading stays. Up to six such rows are tried one by one.

A total label with its amount alone on the next line (`ИТОГО К ОПЛАТЕ:` / `3 980,00`)
is read (`_amount_on_line_or_next`). A total below half of the largest item lowers the
total's field confidence to 0.3, so the footer micro-prompt does not skip it.

## Times

`_TIME_PATTERN` accepts hours 0-23 and minutes 0-59 and may not start inside a longer
clock or decimal (`11.59:48` and `T13:27:04` no longer give `59:48` and `27:04`). After
a date, `H.MM:SS` is read as `H:MM:SS`.

`normalize_time_value()` zero-pads and rejects an impossible time. The atom parser uses
it, so an LLM time such as `26:44` is dropped, not stored.

`finalize_time(extracted, ocr_text)` applies the printed AM/PM marker (`01:34 μ.μ.` is
13:34) and the validity rule. It runs on every extraction path: `extract_from_image`
and `extract_from_images` (decorator in `vision.py`, so a new branch cannot skip it),
both fallbacks (the stage-1 text is passed on), `extract_from_pdf` and
`extract_pdf_via_vision`, and `lt process gemini-vision` / `gemini-batch`. A Gemini
result with no OCR text keeps the model's hour; it is only range-checked.

## Dates

`_date_candidates` collects every date of every pattern. A date on a line labelled as
a next visit, due date, validity, expiry, renewal, booster or warranty (English,
Greek, Russian) is dropped unless it is the only date. The remaining dates keep the
pattern priority of `_DATE_PATTERNS`; inside one pattern a `Date:`-labelled date (also
`HMEP:`, `Дата:`) comes first, then the earlier position. An impossible date such as
`31/02/2026` is skipped.

## Registration and card fields

- A bare Cypriot VAT line with a trailing separator (`10226732M /`) is a VAT number
  only when the check letter is right.
- `V.A.T. No.: 10154482 N T.L.C. No.: 12154482 P` gives VAT `10154482N` and tax id
  `12154482P`. TIC variants (`T.L.C.`, `T.I.C.`, `FIT C NO`) need eight digits and a letter.
- `Tax ID HE 452255` is the tax id `HE 452255`, not part of the address.
- A VAT value must have five or more digits and no slash.
- `card_last4` skips masked numbers under a `TID`, `Terminal`, `MID`, `Merchant` or
  `POS` label (`MID: *********6451` is not the card). Terminal and merchant ids need a
  digit and four characters (`MERCHANT COPY` gives none). Numbers under a loyalty,
  member, bonus or club label are skipped too, masked or not.
- `finalize_card` applies the same test to the digits a model returned: when the text
  prints them only as a loyalty, terminal or merchant id, or as the end of a longer
  unmasked number (`CARD NUMBER: 12345678 Maria`), they are replaced by the card the
  text does print, or dropped.
- A Greek, Russian or Turkish heading such as `ΦΟΡΟΛΟΓΙΚΗ ΝΟΜΙΜΗ ΑΠΟΔΕΙΞΗ` is never the
  vendor.

## Bills paid in several parts

`CASH 21.00 / VISA 102.18` under `TOTAL 123.18` becomes `payments`, one entry per part.

- Two parts are cash (less the change, also `CHANGE DUE`) and one card. Three or more are
  one contiguous block with one cash row, at least one card and at most gift cards
  besides; the parts must add up to the total. Two cards without cash are not a split.
- A card slip that pays exactly one card part joins the bill. A slip whose printed tip
  explains the difference joins too: the purchase total is the bill plus the tip, and the
  tip is an item. A tip that is not printed is never inferred for a split bill.
- When photos of one bill disagree, one photo that shows the parts is enough.
- A bill with several card parts takes one slip for each, each with its own tip. A slip
  with another shop's name or another time does not join, even when a card part happens to
  equal its amount.
- Limit: slips uploaded before their bill can stay purchases of their own when there are two
  or more (the untipped and the tipped copy, or the slips of two card parts).

## Card slips

`classify_ocr_text` treats amount and tip lines in Greek (`ΠΟΣΟ/AMT`, `ΦΙΛΟΔΩΡΗΜΑ/TIP`),
Russian (`Сумма (Руб)`, `Чаевые`) and Turkish (`TUTAR`) as slip lines, and counts
approval words (`ОДОБРЕНО`, `ONAY KODU`, `RRN`), a printed terminal (`Т: 20437252`) and
the MIR card as slip evidence. A text with item rows (`2 x 3,50`, `шт`, `Qty`) keeps the
old signals only, so a receipt with a card block stays a receipt. So does a text with
one priced row and a TOTAL line (a taxi fare, one coffee, parking paid by card).

`_slip_total`: the total line (`ΣΥΝΟΛΟ/TOTAL`, `Итого`) wins; otherwise the amount line
plus a printed tip. The tip line (`ΦΙΛΟΔΩΡΗΜΑ/TIP EUR5,00`, `Чаевые (Руб): 350.00`) becomes
the tip atom of a payment record.

## Tax summary

A VAT-rate column under a `VAT%` header (`2.000 RED BULL 4.20 19.00`) is not the line
total, but only when the value is a rate the receipt prints in its VAT summary. A
`Subtotal` row is never an item.

`_repair_tax_summary_order` reassigns subtotal, VAT and total when the amount column was
read one row off (`Subtotal 4.20 / VAT1 19.00% 3.53 / Total 0.67`). It acts only when
`net + VAT = gross` fails as printed, exactly one assignment satisfies both
`net + VAT = gross` and `VAT = rate x net` (to 0.02), one VAT rate is printed, and no
discount or rounding line exists. `ocr_select.cross_check_total` no longer lets a VAT or
subtotal line confirm a total.

## Printed service charge

Restaurant bills in Kazakhstan print `Обслуживание 10%` or `Надбавка "Обслуживание"`.
The parser records it as one line item named `Обслуживание (service charge)` with
category `adjustment` and subcategory `service`, like the card-slip Tip, so the items add
up to the total (`_record_service_charge`). It is added only when items plus charge equal
the total; an item the parser already made from the line is tagged instead.

The owner has not decided between this and a fact-level field. Everything that depends on
the choice is in `_record_service_charge` and `_service_charge_item`.

## Greek tills

`Qty:1,000 @ 3,70 each` lines (with a colon) are quantity details of the item above, not
item names.

## United States

A text that reads as US (`is_us_text`) gets the layouts of `us_receipt.py` after the generic
pass, and its numeric dates are month first. Rules and limits: [US_RECEIPTS.md](US_RECEIPTS.md).
Card and cash words in the payment-line filter match as words (`chips`, `cashews` and a
chocolate chip cookie are items).
