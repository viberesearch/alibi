# Apple Vision OCR

On a macOS host alibi reads each photo with Apple's Vision text recognizer
(`VNRecognizeTextRequest`, the engine behind iPhone Live Text) next to
glm-ocr, and keeps the better reading per document. Vision runs in about
0.1-0.2 s per photo on Apple silicon; the first call in a process loads the
model (up to ~30 s). No Ollama model is involved.

Code: `alibi/extraction/apple_vision.py` (engine and row rebuild),
`alibi/extraction/ocr_select.py` (selection policy, loop trimming, total
cross-check), `_ocr_with_apple_vision()` in `alibi/extraction/ocr.py`.

## Setup

```bash
uv sync --extra macos
```

The `macos` extra installs `pyobjc-framework-Vision` on darwin only; on Linux
and in CI the extra is empty and the module imports without it.
`is_available()` reports whether Vision can run. Vision is on by default
wherever it is available (`ALIBI_APPLE_VISION_ENABLED=true`). The test suite
sets it to `false` so tests never run the host engine unless they opt in.
On the host the API starts through `scripts/serve.sh`, which names the extra on every
start; a plain `uv sync` removes it, and Vision then stops without an error.

## Routing

1. Vision reads the image (EXIF orientation honoured, accurate level,
   language correction off). Skipped when disabled, unavailable, or the
   folder country is non-Latin with a script Vision does not read (GR, GE,
   AM, ...): those keep the existing glm-ocr / fallback-model routing.
   A folder country RU, UA or BY no longer goes straight to the fallback
   model on a Mac: Vision and glm-ocr read it first. The doctr comparison
   does not run Vision (`use_apple_vision=False`). Multi-image documents and
   the pages of a scanned PDF do, and record one engine per page
   (`apple-vision+glm-ocr`). Text-layer PDFs are not OCR'd at all.
2. glm-ocr reads the image as before (enhanced retry, orientation sweep,
   slicing), but without the fallback model. A looped reading (glm-ocr reads a
   dense receipt several times over, the passes differing by OCR typos) is cut
   to its first pass before selection (`_cut_to_first_period()`; else the
   exact-line `_trim_repetition_loop()`), so the loop cannot outscore a clean
   Vision reading and a Greek document needs no fallback run for it.
3. `select_reading()` picks the main text (below).
4. The fallback model (`ALIBI_OLLAMA_OCR_FALLBACK_MODEL`) runs only when both
   readings are bad: shorter than 30 characters or a repetition loop, or,
   for Vision, a reading that parses to no item, no total and no date (a
   sideways photo without EXIF). A legible glm-ocr reading that the parser
   cannot structure is not bad; today's routing does not re-read it either.
   The fallback reads tall receipts in tiles cut at blank rows
   ([OCR_LONG_RECEIPTS.md](OCR_LONG_RECEIPTS.md)). Its reading replaces the best
   of the two bad ones only when it scores at least as high and carries at least
   as many header fields (date, tax id, total line), or when its items add up
   to the printed total, the kept reading's do not and it has more of them (the
   lost header fields then make the cross-check "partial" and flag the
   document); otherwise the better of the bad readings is kept and the fallback text becomes the cross-check witness.
5. After extraction, the extracted total is looked up in the other reading
   (`cross_check_total()`). It counts as found in decimal form anywhere, or
   as a whole number on a total-like line (so "15:05" or "12/03/2026" never
   match a total of 5 or 12). Found: confidence + `ALIBI_APPLE_VISION_AGREE_BOOST`
   (0.1, capped at 1.0), but only for documents already at or above the 0.5
   review threshold, so the boost never clears a review flag. The other
   reading parses to a different total and does not contain this one:
   `needs_review` (fact status and `_meta.needs_review`). When the other
   reading carries at least two header fields (date, tax id, total line) that
   the kept reading lacks, the pair is `partial` instead of `agree`: no boost,
   `needs_review` (a crop that lost the vendor block still contains the total
   on its payment line).
   Scanned PDFs are checked against the other readings of all pages joined,
   and only when every page has one (a page without it could hold the total).
   Multi-image photo documents are not cross-checked yet.

`_meta.ocr_model` records the engine that produced the kept text
(`apple-vision`, `glm-ocr`, or the fallback model), `_meta.ocr_route` how it
was read (`apple_vision`, glm-ocr's route such as `primary_enhanced`, or the
fallback's such as `fallback_crop_tiled`; see
[OCR_LONG_RECEIPTS.md](OCR_LONG_RECEIPTS.md)), and `_meta.ocr_cross_check`
records `agree` / `disagree` / `partial`. All are optional keys; YAML v5 readers ignore
them.

## Row rebuild

Vision returns one observation per text segment with a bounding box, so an
item name and its right-column price arrive separately. `rebuild_rows()`
groups segments into rows by their vertical centre after removing the page
tilt. `estimate_slope()` tries slopes in [-0.10, 0.10] and keeps the one that
puts the most horizontally disjoint segment pairs on one line; on a tilted
photo a naive y-clustering pairs a price with the next item.
On a short label/amount layout (subtotal, VAT, total) a wrong slope of about
0.1 can score as well as the true slope 0 and move the whole amount column one
row down ("Subtotal 4.20 / VAT 3.53 / Total 0.67"). `best_rows_text()` therefore
builds the slope-0 reading from the same observations whenever the chosen slope
is 0.05 or steeper, and keeps the one the heuristic parser assesses higher
(`ocr_select.assess_reading`; on a tie the reading with fewer amount-only lines wins,
because a correct tilt keeps a label and its amount on one line, then slope 0). No second Vision call is made.
On the 305 prod photos 6 chose a slope of 0.09 or more and 5 of those read worse
than at slope 0, which is why the range stops at 0.10.
`normalize_spaced_decimals()` joins "1. 89" into "1.89" only when no digit,
separator, hyphen or letter is attached ("03. 11.26", "1, 10-13" and "3, 18н"
stay as they are).
`strip_trailing_glyphs()` drops accented Latin letters glued to the digits
that end a segment (`= 159.9ął`, `54.99ł`): Vision writes them where the last
digits of a right-column amount are faint or on a paper curl. The digit they
replace is lost; the fiscal layouts recover such a total from price x qty.

### Parser support for Vision rows

Vision rows differ from glm-ocr lines in ways the RU/KZ fiscal layouts
(`alibi/extraction/fiscal_receipt.py`) now accept:

- a line total missing its last decimal (`89.99 * 1 = 89.9`) or with a
  leading digit read as 0 (`022.87`) is price x qty, when the remaining
  digits agree;
- the item's VAT line merged into its amounts (`НДС 22% 119.99 119.99*1 ШТ
  119.99`, label often misread `НПС`, `HIC`), and the price before discount
  and the discount in front of `price*qty total`;
- Latin look-alikes in the unit (`шT`, `WT`, `UT`, `kг`);
- the unit price on the row below a `Name * 1 = 99.99` row (required: a
  `Карта *4321 = 78.98` row has the same shape without it);
- Magnit rows with a garbled qty column (`IWI -`, `10T`, `0.150KT`) or with
  qty and total lost (`124.99 124.99`), accepted only when the amounts agree,
  only on a receipt that prints the Magnit layout cleanly at least once, and
  not when the next row carries the `price*qty` amounts (a split row).

Known limits: a register that trims a total to one decimal and applies a
line discount under 0.10 (`12.34*1 ШТ 12.3`) gets the undiscounted product;
a name ending in a digit and an accented letter (`Ekmek 2ü`) loses the letter.

Replay (2026-11-10, 174 photos, the cached `ru-RU,en-US` Vision runs, document
type from the stored YAML, items found by price of 949 reference items):
521 -> 606 items from Vision rows, items that match no reference price
204 -> 197. On the stored pipeline text the same change moves 497 -> 509,
unmatched items 1143 -> 1140. An adversarial review on synthetic receipts
(discount, service-charge, payment and bonus rows) shaped the guards above. The setup
differs from the table below (document types), so compare within a run only.

Not covered by the change: receipts typed `payment_confirmation` because a
card slip precedes the receipt (no items are parsed, ~50 reference items),
prices absent from the Vision text (~85), and space-grouped thousands
(`1 300,00`) on KZ/RU restaurant bills, which glm-ocr text shares.

## Selection policy

Each reading is parsed with `parse_ocr_text()` (the parser the pipeline runs
next, ~2 ms) and scored:

    score = priced items + 3 (total found) + 3 (items sum to the total)
            + 0.5 (date found); halved for a repetition loop, whose repeated
            (name, price) items count once

Vision is not eligible when glm-ocr's reading is at least 15% Greek letters
(Vision cannot read Greek and returns look-alike Latin/Cyrillic), when at
least 15% of Vision's word tokens mix Latin and Cyrillic letters, or when
glm-ocr reads a letter at least 3 times that none of the configured languages
covers (Lithuanian ė, į, ų, ū) and Vision's reading lacks it: item names
would lose those letters.

Only an eligible Vision reading trims glm-ocr repetition. The k-th copy of a
line is excess when fewer than k Vision rows contain it (as a substring, or
all of its numbers for a price-column line). A run of 4 or more excess lines
is removed only when it is clearly a loop: a block of two or more lines
repeated at least twice in the run, or 30 lines or more (plus a cut-off last
line that begins a removed one). The first copy of every line stays, and an
item the receipt prints several times stays because Vision sees the repeats.

Otherwise
the higher score wins; ties and `ALIBI_APPLE_VISION_MARGIN` go to glm-ocr,
whose line structure the LLM structuring step is used to.

The weights come from a coarse grid on the replay below (total 0.5-3,
reconciled 1-5, date 0.5-1, extra weight for raw money lines 0-0.5, margin
0-2). The objective moved by under 4% across the grid, and the total weight
mattered most.

## Languages

`ALIBI_APPLE_VISION_LANGUAGES` (default `ru-RU,en-US,de-DE,tr-TR,pl-PL`) sets
the recognition languages in priority order. Vision on macOS 15+ supports en, fr, it, de, es,
pt, ru, uk, tr, pl, cs, nl, sv, da, no, fi, ro, id, ms, vi, zh, ja, ko, th,
ar, hi, mr. Greek, Lithuanian and Kazakh are not supported. On the batch,
`ru-RU` alone, `ru-RU,en-US`, `en-US,ru-RU` and `ru-RU,uk-UA,en-US` gave the
same output on a dense RU receipt. Over all 174 photos, `ru-RU,en-US` and
`ru-RU,en-US,de-DE,tr-TR,pl-PL` returned identical observations, so the
longer list costs nothing on RU. It matters for eligibility: the list says
which accented letters Vision is trusted with.

## Replay on the 2026-11 batch

174 photos, no OCR model calls: cached glm-ocr text (`raw_text` of the batch
run, glm-ocr with qwen3-vl:30b fallback), fresh local Vision runs on a Mac,
and alibi's heuristic parser on (a) the pipeline text, (b) Vision rows,
(c) the selection policy. Scored against reference transcriptions by another
model: items found by price (of 949 reference items), total correct, date
correct, mean vendor similarity, documents flagged for review (parser
confidence < 0.5, a missing vendor/date/total, or a total disagreement).

| Group | Docs | Items | a: items / total / date / vendor / review | b: Vision rows | c: policy |
|-------|-----:|------:|---------------------|---------------------|---------------------|
| RU | 100 | 561 | 282 / 44 / 70 / 0.55 / 45 | 279 / 55 / 82 / 0.61 / 26 | 358 / 60 / 86 / 0.62 / 29 |
| KZ | 16 | 129 | 74 / 6 / 10 / 0.77 / 7 | 77 / 5 / 11 / 0.76 / 5 | 90 / 7 / 11 / 0.76 / 5 |
| CY, English | 23 | 83 | 72 / 21 / 19 / 0.90 / 4 | 75 / 14 / 20 / 0.69 / 5 | 74 / 21 / 19 / 0.90 / 4 |
| CY, Greek | 12 | 90 | 60 / 5 / 8 / 0.51 / 3 | 77 / 3 / 10 / 0.28 / 1 | 60 / 5 / 8 / 0.51 / 3 |
| AT/DE | 12 | 70 | 38 / 1 / 9 / 0.79 / 3 | 30 / 3 / 10 / 0.86 / 2 | 38 / 2 / 10 / 0.79 / 2 |
| LT | 5 | 6 | 2 / 1 / 4 / 0.65 / 1 | 3 / 1 / 4 / 0.68 / 1 | 3 / 1 / 4 / 0.67 / 1 |
| TR/PL/GE | 6 | 10 | 6 / 1 / 3 / 0.41 / 4 | 6 / 1 / 3 / 0.58 / 4 | 7 / 1 / 3 / 0.45 / 4 |
| All | 174 | 949 | 534 / 79 / 123 / 0.63 / 67 | 547 / 82 / 140 / 0.63 / 44 | 630 / 97 / 141 / 0.67 / 48 |

- Vision was kept for 47 documents (33 RU, 5 KZ, 4 CY English, 3 AT/DE, 1 LT,
  1 PL), glm-ocr for 120. Seven go to the fallback model (4 Greek CY, 2 LT
  where glm-ocr looped and Vision is not eligible, 1 RU card slip where
  glm-ocr looped and Vision parsed nothing); the replay scores them with the
  batch text.
- The tilt-corrected rebuild finds 749 reference prices anywhere in the text
  vs 733 for naive y-clustering and 563 for glm-ocr; the parser then
  structures 547 vs 529 items.
- Loop trimming changed 61 glm-ocr texts (a 343-line card slip back to 20
  lines). On its own it moves the parser scores by 2 items, because the
  parser already ignores most repeats; its value is a clean `raw_text` and a
  fair score for glm-ocr in the selection.
- The extracted total was found in the other reading for 86 documents; no
  document had a disagreeing total.
- Worse than (a) on some measure, 5 documents: ru_IMG_1768 and ru_IMG_1836
  lose 1-2 items because Vision's reading wins on the total (glm-ocr found
  none) but merged an item row. ru_IMG_1856 loses 1 item: its glm-ocr loop is
  not a clear loop under the trimming rule, so the loop penalty lets Vision
  win, and Vision misread one price. ru_IMG_1809 gains
  5 items, the total and the date, while its vendor score drops because
  Vision also reads the store name ("Магнит Вольфсбург" vs "Магнит").
  ru_IMG_1769 gains 5 items and is now flagged for review because neither
  total nor date parses from either reading.

Limits: (a) contains qwen3-vl:30b text where glm-ocr failed in the batch run;
with Vision available those documents get glm-ocr alone, so (c) is an upper
bound there. The reference transcriptions are hints, not ground truth.
