# Multi-Country Receipts

How alibi decides country, currency, totals and items for receipts from
different countries, and how OCR is routed for scripts the primary model
reads badly (including Apple Vision on a macOS host). Measured on the 2026-11 batch of 174 photos (RU, CY, KZ, AT, LT,
TR, PL, DE, GE).

## Country comes from the document

Folder names and `_config.yaml` defaults are hints at most. Owners sort
photos ad hoc, and documents arriving through Telegram or the inbox root carry
no folder at all. `infer_jurisdiction_with_basis()` in
`alibi/normalizers/jurisdiction.py` returns the country and the evidence
behind it, stored as `country_basis`:

| Basis | Evidence | Strength |
|-------|----------|----------|
| `fiscal_qr` | A decoded fiscal QR code (see below) | strong |
| `document` | Tax ids, currency words, place names, fiscal markers | strong |
| `manual` | Set by a person in the `.alibi.yaml` | strong |
| `trip` | Facts within 2 days are all from one country | strong |
| `script` | Cyrillic or Greek script with no other signal | weak |
| `folder` | Only the folder default applied | weak |

Inference order: fiscal QR, a printed US address (state and ZIP), North Cyprus, Canada, Austria, LT / PL / DE / IT /
GE, Turkey, Kazakhstan, Russia, Greece, Cyprus, the vendor's VAT number,
Cyrillic-script fallback, currency fallback, Greek-script fallback. The VAT step reads the
country from `vendor_vat` when it passes `eu_vat_valid` (EU prefix and format;
a bare eight-digit number with a valid Cypriot check letter counts as CY), so
a receipt that names no known place still gets its country. Kazakhstan wins over Russia on a tenge cue
(`₸`, `ТЕНГЕ`, `ТГ` next to an amount); weaker KZ signals (БИН / ИИН, `.kz`
domains, Kazakh letters ӘҒҚҢӨҰҮҺ) count only when no Russia-only cue (ФНС,
ККТ, nalog.ru) is present.

OCR may read a Greek receipt partly or wholly as Cyrillic and Latin look-alikes
("ВАΣІΛΕΩΣ", "АР. ФПА", "УПЕРАГОРА"). The Cyprus step also looks for its Greek
markers (ΦΠΑ, Greek place names) in the text folded to Greek, and the
Cyrillic-script fallback is skipped when Greek letters outnumber Cyrillic ones.
The bare Polish cues (NIP, PTU, PLN, a zł amount) count only when no Cyprus
place is printed: a Nicosia invoice listed a product code "NIP". The words
POLSKA / POLAND (product names such as "Sour Cream Polska") yield to any Cyprus
place or ΦΠΑ; a Polish city name does not. Names shared with Greece
(Agios Athanasios, Episkopi, Pyrgos, Aradippou) are Cyprus only beside a
four-digit Cypriot postcode.

Greece and Cyprus share the ΦΠΑ marker and Greek script, so the Greece step
(before Cyprus) needs a cue Cyprus does not print: an EL / GR VAT number or a
nine-digit number after the label ΑΦΜ (`AΦΜ`, `АФМ`, `AFM`, ...) that passes the
AFM check digit (`afm_valid`; a Greek receipt prints it without the EL prefix);
a Greek city with a five-digit postcode, or the country name, in the vendor's
address; or the 24% rate (or 13% with 6%) on a ΦΠΑ line; the rate counts only on that
line (or the one after a bare ΦΠΑ), and a Cyprus rate 19, 5 or 3 there vetoes
it (a discount line "24,00%" is not VAT). A Cyprus place in the
vendor fields vetoes all of them, and the weaker ones are vetoed by a Cyprus
place anywhere. A Cyprus word in an item line (`HALLOUMI CYPRUS`) does not
outvote a valid AFM. A restaurant named "Athens Grill" in Limassol stays Cyprus.
Greek text with no such cue stays CY / `script` (weak), which trip context may
move to GR. Italy: Italian fiscal wording (P.IVA with 11 digits, DOCUMENTO
COMMERCIALE, TOTALE COMPLESSIVO) or an Italian city ending the vendor's address (the last
comma-separated part: "Napoli Pizza, Makarios Ave 12" is not Italy). The city
rule runs after every place and tax rule and is vetoed by a Cyprus place, ΦΠΑ,
or a vendor VAT number of another country.

`apply_trip_context()` (`alibi/processing/trip_context.py`) runs only when
the basis is weak. It looks at facts within +-2 days in the same script
group and adopts their country when at least 75% of at least 2 facts agree.
A receipt or invoice that prints another currency and none of the trip
country's keeps no trip country (a layover shop in EUR during a Canada trip);
a card slip may print the card's currency and still gets it. The lari counts
as printed only as the word `GEL`, `₾` or `ლარი` (a cashier named AGGELA is
not). A `trip` basis survives later re-processing unless new evidence is
`fiscal_qr` or `document`.

The `.alibi.yaml` is the source of truth on re-ingest. When it records a
country with basis `manual`, `document` or `fiscal_qr`, `apply_jurisdiction()`
keeps that country and its currency and only fills an empty currency from the
country. A YAML `date` is kept as written (range check only) and is never
replaced by a date found in `raw_text`; that correction applies to fresh
extractions only. A document with no vendor still gives its facts a country,
carried on the datetime atom.

### Trip context after a batch

`reapply_trip_context()` re-applies trip context to weak documents once a batch
is stored (`lt process`, the upload paths, `lt maintain trip-context`), and
`lt maintain jurisdiction` re-derives the country of documents stored before
`country_basis` existed. Rules, safeguards and the legacy pass:
[TRIP_CONTEXT.md](TRIP_CONTEXT.md).

## Fiscal QR codes

`alibi/extraction/fiscal_qr.py` decodes QR codes with OpenCV's WeChat
detector (full size, then 0.5x and 0.35x) and falls back to zxing-cpp. Three
formats are parsed:

| Country | Format | Gives |
|---------|--------|-------|
| RU | `t=20260115T0930&s=1234.50&fn=..&i=..&fp=..&n=1` | total, timestamp, FN ids, operation |
| KZ | `http://consumer.oofd.kz?i=..&f=..&s=987.00&t=20260220T141500` | total, timestamp |
| AT | `_R1-AT1_<cashbox>_<receipt>_<ISO time>_<5 tax-rate amounts>_...` | total (sum of the five), timestamp |

The QR total and date replace the OCR values; the replaced values are kept
under `fiscal_qr.applied` (`total_was`, `date_was`). Payment-link QR codes
(Kaspi, Halyk) are not fiscal and are ignored. On thermal-paper photos about
44% of RU/KZ fiscal QR codes decode.

Decoders are in the `qr` extra (`uv sync --extra qr`; included in `all`).
`python-doctr` (extra `ocr`) depends on `opencv-python`, whose `cv2` would
overwrite the contrib build and remove the WeChat detector, so
`[tool.uv] override-dependencies` drops `opencv-python` and both extras use
`opencv-contrib-python-headless` 4.x.

## OCR routing

glm-ocr (the primary OCR model) aborts with HTTP 500 "token repeat limit
reached" on dense Cyrillic thermal receipts, or returns a repetition loop
(2-10% distinct lines). `ocr_image_with_retry()` in
`alibi/extraction/ocr.py` treats both as a failed read and runs the fallback
model (`ALIBI_OLLAMA_OCR_FALLBACK_MODEL`) on the paper region cropped from
the photo (`_paper_box`) at `ALIBI_OCR_FALLBACK_MAX_DIM` (1600) pixels with
`ALIBI_OCR_FALLBACK_TIMEOUT` (300) seconds. A looping primary read is kept
only when it scores clearly better than the fallback read, and then without
its loop (`_trim_repetition_loop`): it is cut where every later line has
already occurred, provided the cut-off tail repeats one block in order. A bulk
receipt whose few products recur in any order is not cut. If the model
aborts on the crop, the fallback is tried once more on the uncropped photo.

Bake-off on six dense RU/KZ receipts (item price recall against a reference
transcription):

| Model | Image | Receipts read | Time per receipt |
|-------|-------|---------------|------------------|
| glm-ocr | 1008px full | 3/6 | 12-50 s |
| glm-ocr | 1600px crop | 2/6 | 7-44 s |
| gemma4:12b-mlx | 1008px full | 1/6 | 671-906 s (timeouts) |
| gemma4:12b-mlx | 1600px crop | 2/6 | 413-1812 s |
| qwen3-vl:30b | 1600px crop | 6/6 | 42-157 s |

Recommended fallback: `qwen4:35b-a3b` since 2026-12-05 (20 photos of the 2026-11
batch: 52 vs 38 of 69 line items, 5x faster than `qwen3-vl:30b`). A folder `_config.yaml` that names a
non-Latin country sends documents straight to the fallback model, except on
a Mac with Apple Vision: there RU, UA and BY are read by Vision and glm-ocr
first, and the fallback runs only when both readings fail (below).

### Apple Vision on a macOS host

With `uv sync --extra macos` on a Mac, Apple Vision (`VNRecognizeTextRequest`)
reads each photo in ~0.2 s before glm-ocr. The reading with the better parser
score (priced items, a total, items that sum to it, a date; loops halved)
becomes the main text, and the other one cross-checks the extracted total:
found there, confidence rises; a different total there, `needs_review`.
glm-ocr repetition loops are trimmed where Vision does not show the repeats.
The fallback model (with tiles for tall receipts, below) then runs only when
both readings are empty or loops, so dense RU receipts rarely wait minutes
for qwen3-vl.

Vision reads Cyrillic (ru, uk) and most Latin languages, not Greek,
Lithuanian or Kazakh letters. A document whose glm-ocr text is 15% Greek or
more, or carries accented letters outside the configured Vision languages
that Vision's reading lacks, keeps glm-ocr; a folder country with an
unreadable script (GR, GE, ...) skips Vision. On the 174-document replay the policy raised parser item
matches from 534 to 630 of 949, correct totals from 79 to 97 and dates from
123 to 141, with no country group worse. Details, languages and the
per-group table: [APPLE_VISION_OCR.md](APPLE_VISION_OCR.md).

When every extraction route fails (the two-stage pipeline raises
`VisionExtractionError`, then the legacy vision fallback also fails, or the
extraction returns no data), the pipeline returns
`ProcessingResult(success=False, error="Extraction failed: <reason>")`. Nothing
is stored. `lt process` counts the file under `Errors` and prints the reason.
The same applies to document groups.

### Long receipts and OCR provenance

The fallback model reads tall receipts in tiles cut at blank rows between
printed lines (one request would spend the output cap on the model's
reasoning), and `_meta.ocr_model` / `_meta.ocr_route` record which engine
produced the kept text and how. Details, routes and measurements:
[OCR_LONG_RECEIPTS.md](OCR_LONG_RECEIPTS.md).

## RU / KZ cash-register receipts

`alibi/extraction/fiscal_receipt.py` runs after the generic parser when the
text is Cyrillic and carries fiscal markers (ККТ, ФН, ИНН, БИН, КАССОВЫЙ ЧЕК,
ИТОГ ...). Item layouts, with the name on the preceding line unless inline:

| Layout | Example | Seen at |
|--------|---------|---------|
| qty x price = total | `1.000 x 180.50 =180.50` | cafes |
| price * qty unit total | `169.99*1 ШТ 169.99` (an `НДС 22% ..` line may sit between) | Perekrestok |
| price, discounted, qty, total | `129.99 129.99 0.744КГ 96.71` | Magnit |
| inline | `Чай 390.00 *1 шт. =390.00` | ATOL registers |
| inline, total next line | `Name 407.00 *1` / `=407.00` | KZ registers |

VAT, discount, price and product-code lines (`НДС ..`, `СКИДКА =`, `ЦЕНА =`,
`ntn:`) are attached to items, not read as items. Free modifiers
(`-сосновый лес 0.00 *1`) are dropped. The vendor is taken from the footer:
the trade name after "Место расчетов" (store codes such as "В309. Универсам
76" are rejected), the legal entity (ООО / АО / ИП / ТОО, long forms
shortened) and the ИНН / БИН. Totals: `ИТОГ`, `ИТОГ:` mid-line,
`Итог с учетом скидок:` with the amount on the next line, and the payment
line (`БЕЗНАЛИЧНЫМИ =..`) as a last resort; `ПОДЫТОГ` and `ИТОГ БЕЗ СКИДОК`
are subtotals.

Register variants normalized before matching: a unit between quantity and
`x` (`1 шт. Х 750.00`), `≡` for `=`, a whole-number total (`=500`), and a
trailing `_НДС 22%`, `Р` or `(` after the total.

OCR variants (mostly Apple Vision rows, see `docs/APPLE_VISION_OCR.md`): a
merged `НДС n% price` prefix before `price*qty total`, Latin look-alikes in the
unit (`шT`, `kг`), a total with a lost last decimal or a leading 0 (taken from
price x qty), the unit price on the next row, and Magnit rows with a garbled or
lost qty column (only on receipts that also print a clean Magnit row).

Two-digit years (`18.07.26`) are parsed as 20yy.

## One merchant under several names

Names are evidence for clustering; the ИНН (or VAT) is identity. Rules for
legal names, sole-trader initials, name-only identities and the one-id-per-cloud
check are in [VENDOR_IDENTITY.md](VENDOR_IDENTITY.md).

## Restaurant guest bills

Guest bills (ГОСТЕВОЙ СЧЕТ, `Чек #.. Стол ..`) print the time the order was
opened (`Открыт 16:11`), which can be 30-150 minutes before the card slip. The
same-day time veto in cloud formation would then split one purchase into two
facts. The parser therefore takes the document time from a `Закрыт`, `Печать`
or `Расчет` time on the same bill. When only `Открыт` is printed, `time` stays
empty (or comes from another time on the page) and the open time goes to
`_order_opened_time`, an internal key that is not written to the YAML. A
shift line (`Кассовая смена открыта`) is not an order-open time.

## Star banners

A header row wrapped in asterisks is a banner. If the inner text is a shop name
(`* ΣΚΛΑΒΕΝΙΤΗΣ COLUMBIA *`), the stars are stripped and it is a vendor
candidate. Terminal and receipt labels (`** SEATIN **`, `** CUSTOMER COPY **`,
`** Split Payment **`, `** Costumer Receipt **`, receipt-kind words in Greek and
Russian) and banners with Latin, Greek and Cyrillic letters mixed in one word
(OCR garble) are skipped, so the next header line is the vendor.

## Greek-Cypriot registers

Supermarket registers (Sklavenitis and others) print a VAT-rate column after
each line amount (`ΑΓΚΙΝΑΡΕΣ 750g   6,98   5,00%`), often with the barcode on
the line above the name. When at least two lines end in such a rate, the
parser drops the column before item extraction.

## Declined card slips

A slip with no items and a short line such as DECLINED, ОТКЛОНЕНО, ОТКАЗ,
ΑΠΟΡΡΙΦΘΗΚΕ or ABGELEHNT gets `transaction_status: declined`. The document is
stored, but no fact is created, so a declined attempt followed by an approved
retry is not counted twice.

## United States

US documents (grocery, pharmacy, gas, restaurant check, card slip, hotel folio, ride-share
e-mail, online invoice) are read by `alibi/extraction/us_receipt.py`; details, limits and the
tip rules are in [US_RECEIPTS.md](US_RECEIPTS.md).

- Country `US` comes from a printed `City, ST 12345` before any place name (so `Waterloo, IA`
  is not Canada), else from a US phone or `$` price with US wording; Canadian province and
  postal codes, area codes and HST/QST give `CA`. Currency USD, EUR rate from the ECB.
- Dates are month first (`12/05/2026` is 5 December); the day-first reading is kept elsewhere.
- Sales tax is added on top: items add up to the subtotal, tax is `tax` with its rate (not an
  item), a printed tip or `Gratuity included` row is an item (`adjustment > tip`,
  `adjustment > service_charge`), a suggested-tip table is ignored.
- A check and its tipped card slip join one purchase, also when the slip prints only the name
  and the card block. Identity is the name; there is no VAT number.
- Canadian receipts use the same item and tax reader (TPS/TVQ/HST/GST added on top, `FP` or
  `-HST` after the price); a slip may print the year first (`26/04/22`): [US_RECEIPTS.md](US_RECEIPTS.md#canada-round-9).

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `ALIBI_OLLAMA_OCR_FALLBACK_MODEL` | none | Fallback OCR model; `qwen4:35b-a3b` recommended (`qwen3-vl:30b` before 2026-12-05) |
| `ALIBI_OCR_FALLBACK_MAX_DIM` | 1600 | Fallback image size after paper crop |
| `ALIBI_OCR_FALLBACK_TIMEOUT` | 300 | Fallback request timeout (s) |
| `ALIBI_OCR_TILE_MIN_ASPECT` | 2.0 | Crop aspect (long/short side) from which the fallback reads in tiles |
| `ALIBI_OCR_TILE_ASPECT` | 1.6 | Largest tile height as a multiple of its width (before moving cuts to blank rows) |
| `ALIBI_OCR_TILE_OVERLAP` | 0.2 | Overlap share used only at a boundary without a blank row (bounded to 0-0.5) |
| `ALIBI_OLLAMA_OCR_NUM_PREDICT` | 4096 | Output cap for OCR calls (stops runaway loops) |
| `ALIBI_APPLE_VISION_ENABLED` | true | Apple Vision OCR when available (macOS, `--extra macos`) |
| `ALIBI_APPLE_VISION_LANGUAGES` | ru-RU,en-US,de-DE,tr-TR,pl-PL | Vision recognition languages, priority order |
| `ALIBI_APPLE_VISION_MARGIN` | 0.0 | Score margin Vision needs over glm-ocr |
| `ALIBI_APPLE_VISION_AGREE_BOOST` | 0.1 | Confidence added when both readings contain the total |
