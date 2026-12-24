# Long Receipts in the OCR Fallback

How the OCR fallback model reads tall receipts, and how `_meta` records which
engine produced the OCR text. Routing order on a Mac: Apple Vision and glm-ocr
read the photo first ([APPLE_VISION_OCR.md](APPLE_VISION_OCR.md)); the fallback
model runs only when both readings are bad, and reads tall crops in tiles as
described here. Without Vision, glm-ocr failures (or a non-Latin folder
country) lead to the same fallback ([MULTI_COUNTRY_RECEIPTS.md](MULTI_COUNTRY_RECEIPTS.md#ocr-routing)).

## Why tiles

`qwen3-vl:30b` reasons before it answers, and the reasoning counts against
`ALIBI_OLLAMA_OCR_NUM_PREDICT` (4096 tokens). It transcribes the receipt once
while reasoning and again as the answer, so a receipt with 15-20 items spends
the whole cap on reasoning and returns an empty or partial `response`
(`done_reason: length`). `think: false` is ignored by this model. Reading the
whole crop in one request therefore returned 2-9 of 14-19 items on four tall
receipts, and the old band slicing (aspect above 3) returned only the lower
part of one 19-item receipt.

## Gap-cut tiles

The fallback now reads a tall crop (long side at least
`ALIBI_OCR_TILE_MIN_ASPECT` times the short side, default 2.0) in tiles cut
from the full-resolution crop at blank rows between printed lines, and simply
concatenates the tile texts (`_plan_tiles`, `_ocr_tiled`). Removing repeated
text from overlapping tiles proved unreliable on receipts, which often print
the same item or price on neighbouring lines.

- The crop is divided into the fewest equal tiles no taller than
  `ALIBI_OCR_TILE_ASPECT` (1.6) times its width. Each boundary then moves to
  the widest blank band within 15% of the tile height, cut at the band's
  cleanest row (`_row_ink`, `_blank_bands`, `_gap_near`).
- A pixel is ink when it is at least 30 gray levels and 15% darker than the
  local paper level (90th percentile of blocks of 1/20 of the width,
  interpolated), so faded print, a glare stripe or a shadow still count; a
  single global threshold missed faint lines and cut through them. Off-paper
  pixels (reverse-print bars, filled logos) count too, minus a slowly varying
  baseline from a tilted paper edge; columns that are ink or off the paper in
  most rows (a straight border) are left out.
- A row is blank when it holds at most 0.4% of the width (at least 2) ink
  pixels more than the cleanest rows (2nd percentile), which tolerates the
  fringe of a slightly tilted line but not a line holding one digit. A band is
  at least 3 rows tall and at most 4 times the median gap between lines: a
  wider "gap" may hide a line too faint to see.
- Where no band is found (dense or skewed print), that one boundary falls back
  to tiles overlapping by `ALIBI_OCR_TILE_OVERLAP` (20%, bounded to 0-0.5),
  merged by `_merge_overlapping_texts`, and the route gets `_overlap`. The log
  line `Reading <file> in N tiles: X cut at blank rows, Y overlapping` counts
  both kinds.
- Each tile is resized to `ALIBI_OCR_FALLBACK_MAX_DIM`. A tile that still hits
  the cap (dense Cyrillic/Kazakh text) is cut in two at a blank band near its
  middle (overlapping halves when there is none), up to two levels deep. If
  both halves fail, the capped read of the whole tile is kept. Any other
  failure is retried once, and a tile that fails twice (qwen3-vl aborts some
  images with HTTP 500, the same way each time) is split the same way.
- Photos with an aspect above 3 also go to the tiles when the fallback model
  reads them, not to the band slicer, which skips a band that hits the cap
  without trace.

## Overlap merge (fallback only)

The overlap merge compares the tails of the upper tile that start at a line
with the head of the lower tile as token streams (numbers exact, line breaks
ignored, Latin look-alikes read as Cyrillic, separator rows as one token).
The match must be anchored at both edges, each allowed one cut or garbled
line. Candidates rank by skipped edge lines, match density, then closeness to
the overlap the geometry predicts (this decides how many items of an identical
run are overlap). The join is placed at a line break both tiles share nearest
the middle of the overlap.

## Failures and cost

When some tiles fail, the tiles that were read are joined (each side of a
failed tile separately) and kept if they hold more text than a one-pass read
(route `*_tiled_partial`). A one-pass read that stops at the cap is redone in tiles
when the crop is taller than wide; a crop that fits in one tile is split in
halves at once. A truncated read that is kept anyway gets route
`*_truncated`. Cost: a tall receipt took 2-4 minutes with `qwen3-vl:30b`
(2-3 tiles, longer while another model shares the Ollama host). Results on four tall RU/KZ receipts: see the decision trace
`2026-11-10_ocr_provenance_long_receipts.yaml`.

A reading that ends in filler without digits (`---` and `The image contains text:` hundreds of times) is cut where the filler starts, so its loop penalty no longer loses the selection to a worse Vision reading (`_is_filler`). The orientation check also looks at the text with its loop removed: the loop's fences count as symbol noise and used to send an upright slip through three more looping reads.

## Paper crop

The fallback reads the photo cut to the paper (`_paper_box`). The box is the
longest run of paper-bright columns, then rows, where bright is above the Otsu
threshold of the downscaled photo (so a shadowed lower half still counts as
paper). Runs less than 6% of the axis apart are one run (a grey band or table
header printed on the receipt must not split it), and the run grows over
adjacent rows or columns that still hold paper-bright pixels, so printed text
is never left outside the crop. A second sheet further away is not merged, and
a photo whose paper fills the frame is not cropped. On 393 photos of the 2026
batch the previous box (single longest run, global threshold) lost the header,
the footer or a side of the receipt on 320; the new box never shrinks it.

## Provenance

`_meta.ocr_model` is the engine or model that produced the kept text
(`apple-vision`, `glm-ocr` or the fallback model; one per page, joined with
`+`, for multi-image documents) and `_meta.ocr_route` says how it was read
(also per page). `_meta.ocr_cross_check` (`agree` / `disagree` / `partial`)
compares the total with the other reading when Apple Vision ran (single photos
and scanned PDFs); `partial` means the totals agree but the kept reading lacks
header fields the other one has, and flags the document for review
([APPLE_VISION_OCR.md](APPLE_VISION_OCR.md)).

| Route | Meaning |
|-------|---------|
| `apple_vision` | Apple Vision's reading kept over glm-ocr's |
| `primary`, `primary_enhanced`, `primary_rotated_<deg>`, `primary_sliced` | primary model (`fallback_*` prefix when the model is the fallback chosen up front for a non-Latin country) |
| `fallback_crop` | fallback model, paper crop, one request |
| `fallback_crop_tiled` | fallback model, paper crop, tiles cut at blank rows |
| `*_tiled_overlap` | tiled read where some boundary had no blank row and overlapping tiles were merged |
| `fallback_full` | fallback model, whole photo (no paper region found, or the crop read aborted) |
| `fallback_full_tiled`, `fallback_crop_sliced`, `fallback_full_sliced` | tiled whole photo, or banded wide images |
| `*_tiled_partial`, `*_tiled_overlap_partial` | tiled read with a tile missing, kept because it was longer than the one-pass read |
| `*_truncated` | one-pass read that stopped at the output cap, kept because nothing better was read |

Files written before this field exist lack `ocr_route`; readers ignore the
key, and `_meta.version` stays 5.
