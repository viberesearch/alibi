# Vendor Identity

> How alibi decides that two documents come from the same merchant.
> Part of the multi-country receipt work; see [MULTI_COUNTRY_RECEIPTS.md](MULTI_COUNTRY_RECEIPTS.md).

## One merchant under several names

Names are evidence for clustering; the ИНН (or VAT) is identity. A name, legal
name or sole-trader match may help documents of one purchase into one cloud,
but it never makes two documents the same vendor identity, and a cloud never
contains two different registration ids. "ООО Торговый дом", or any legal name,
can be several firms.

Documents of one purchase often name the merchant differently: a goods
receipt headed by a brand and a fiscal receipt headed by the legal entity, or
a bill that prints "ИП Иванов П.С." and a card slip that prints "ИП Иванов
Пётр Сергеевич".

Clustering (cloud formation and collapse):

- `get_bundle_summaries_for_vendor` (candidate set): when the new document has
  a tax id, only bundles with that id, the same trade or legal name, or an
  acquirer name were loaded. A twin without the tax id and with another
  trade name was never compared; its legal name now widens the set.
- `_vendor_name_score`: trade and legal names score as before (exact 1,
  containment 0.8). A sole trader matches across initials and full names
  (`sole_trader_names_match` in `alibi/normalizers/vendors.py`: same surname,
  each given-name part equal or an initial of the other, "ИП" on at least one
  side) for 0.8. Initials that fit two different traders among the bundles
  with the same amount and date ("И.И." for "Иван Иванович" and "Игорь
  Ильич") score 0 (`_ambiguous_sole_traders`). A generic legal name scores
  nothing. The name score is only the 0.3 vendor weight; amount and date
  still have to agree.
- `find_cloud_for_bundle`: before a bundle joins a cloud, its registration id
  is checked against every member of that cloud, loaded from the database, not
  only the best-scoring one. A member with a clearly different id (the same
  test as `_vendor_score`, so OCR variants still pass) makes the bundle try
  the next cloud. `noid_` name hashes are not registration ids, and payment
  intermediaries carry none. One exception (owner, 2026-11-14): a card slip
  that prints a tip and pays exactly a receipt's total (`_printed_tip_pays`)
  joins that receipt even when the terminal is registered to another company,
  such as a hotel's terminal at a restaurant it leases out. It applies only to
  a bill that prints no payment of its own, a tip of at most 30%, and when no
  receipt of the slip's own registration offers the same tip; the fact keeps
  the receipt's registration (the pipeline's canonical identity key replaces
  it only when it names the same company). When another shop's unpaid bill
  with the same cents arrives first, the slip joins it; its own receipt
  arriving later takes it back (`find_tipped_slip_for_receipt`, run by the
  pipeline after the receipt is placed; see "Receipt and slip pairing
  evidence").
- `try_collapse` (vendor corroboration, the 0.3 vendor weight): the documents
  of one cloud corroborate the vendor when any trade or legal name matches
  (`_bundles_share_vendor`), when every bundle prints the same merchant
  registration (`_bundles_share_registration`, country code aside), or when
  every bundle has the same registry identity (`registry_ids`, see below).
  Payment intermediaries (their printed registration included) and generic
  names are skipped. Corroboration never replaces the amount: a basket and a
  slip with equal totals and one vendor are 0.4 + 0.3 + 0.2 and confirmed;
  two duplicate baskets are 0.7 and stay partial.

Identity (`ensure_vendor_identity`): two kinds that never mix.

- Registered identities carry a VAT or tax id. A document joins one, and adds
  its members to it, only when the identity carries its vendor_key, VAT or tax
  id, or an OCR variant of that VAT confirmed by the name
  (`_find_vendor_fuzzy`). Only id passes run for such a document
  (`_resolve_registered_identity`), so a name-only namesake cannot shadow the
  registered identity. A document with a registration id that matched nothing
  gets a new registered identity, even if its name equals another identity's.
  A registered identity never gains a document, or its ids, by name alone.
- Check digits (`alibi/normalizers/tax_ids.py`): RU ИНН (10 and 12 digits) and
  KZ БИН/ИИН (12 digits). Two ids that both pass and differ are two vendors,
  in identities and in formation, however alike they look. Fuzzy id matching
  applies only when at least one side fails its check digit (an OCR misread)
  or has a format without one (EU VAT). A misread that fails its check digit
  joins the identity but is not stored, so the next misread cannot match it.
- A Greek ΑΦΜ is printed as nine bare digits (no `EL`), and the vendor id and
  vendor_key are those digits. It has a check digit (`afm_valid`), which the
  jurisdiction step uses to accept an `ΑΦΜ` label or an `EL` / `GR` VAT number
  as Greek evidence. It is not in the identity check-digit rule above, because
  a bare nine-digit number is also a German or Portuguese id format.
- The vendor_key of an identity's facts (`get_canonical_vendor_key`) comes
  from one of its VAT members (`_pick_canonical_vat`): a number in its
  country's VAT format first (EU format table and the Cypriot check letter in
  `eu_vat_valid`, or the RU/KZ check digit), then the number printed on more
  documents, then a Cypriot-shaped bare number, the shorter one, and the
  alphabetical order. A misread that drops a digit (CY1043131S against the
  printed CY10431313S) fails the format and never becomes the key. The EU
  format check is not used to tell two vendors apart: a Cypriot company's
  VAT (10…) and TIC (12…) both pass it.
- A VAT that `check_vendor_details` knows from history for the vendor goes to
  `extracted["_enriched"]["vendor_vat_inferred"]`, not `vendor_vat`: it is not
  identity evidence and does not reach the vendor atom or cloud formation.
- Name-only identities carry no VAT or tax id. A document without one joins a
  name-only identity by trade name (exact, slug, then fuzzy), or creates one,
  so per-vendor template learning still works for small cafes and slips. A
  name-only identity never gains a registration id, and a document that
  carries one never joins it by name. A generic name gets no identity.
- Manual sources (`correction`, `user`) are a person's decision and still link
  by name.
- A card-terminal label the owner assigned to a merchant ("Multicook" is
  M.Y.R CYPRUS SOLUTIONS LTD's, "NOMAD BREAD & COFFEE" is S & A Hospitality's,
  "Кофемания Кудринская" is a venue of ООО "Кристель") is recorded with
  `services.identity.link_vendor_label`: the label's name and slug become `user`
  members of the merchant's identity, and a name-only identity holding the label
  is merged into it. A later document that prints only the label resolves to the
  merchant instead of creating a new name-only identity.
- The legal name is stored as a `legal_name` member (migration 047).
- `find_vendor_identity` remains a lookup for templates, display and search.
  Its name passes skip identities whose tax ids differ from the document's,
  ignore `noid_` keys as registrations, and reach an identity through a legal
  name only when the document carries that legal name.

Names that never count anywhere: a payment intermediary's name, and a generic
name (`is_generic_legal_name`): only legal forms ("ООО", "ИП", "ТОО", "LTD")
and common descriptors ("Торговый дом", "Магазин", "Продукты", "Market",
"Trading", "Shop"), or under four characters once those are removed.

`_vendor_score` scores 0 for two summaries that carry different
`identity_id`s, whatever the names or tax ids say: they may be a manual split
or two franchisees.

Cloud formation also looks up each candidate's `registry_identity_id` with
`exact_vendor_identity_id`: a vendor key, or a name that exactly one identity
holds as the owner's decision (`user` or `correction` member), with no fuzzy
pass. Names the system learned by itself do not count: a generic name ("MINI
MARKET") or a card acquirer's name absorbed by one registered merchant would
pair other shops' slips with it. Two bundles with the same registry identity
score 1, so a label slip pairs with the merchant's receipt. Different registry
identities veto nothing in the vendor score, but they do end a name-only pairing
(`_same_instant_pair`): a label the owner linked to another company stays apart.

A receipt and its card slip one calendar day apart are compared by full date
and time (`_minutes_apart`); a day misread by one pairs only with printed proof
of one payment (see "Receipt and slip pairing evidence" below).

## History lookups and enrichment (`alibi/extraction/historical.py`)

Before a document is stored, `apply_historical_corrections` looks the vendor up
in earlier data. A name is evidence there too, so:

- **A name never copies a registration.** When a document prints a registration,
  facts of the same name keep their `noid_` vendor_key; they gain a registration
  key only from their own document, or when the owner records the label
  (`link_vendor_label`). Two companies named alike stay separate (the former
  `backfill_vendor_key` did the opposite and is gone).
- **No substring lookups.** A name-only vendor is found by the same slug
  (`normalize_vendor_slug`: case, punctuation, legal suffix), never by
  `LIKE %name%` ("MM" is not "JIMMYS SUPERMARKET", "LIDL" is not "LIDL
  Cyprus"). A registered vendor's history is its vendor keys alone (the
  registration key and the vendor keys of the identity that holds it), so
  "LIDL" and "LIDL Cyprus" share details through one registration.
- **Enrichment stays apart from print.** Phone, website and a known VAT that
  history supplies for a document that prints none go to
  `extracted["_enriched"]` (diagnostics, never read by atoms, never written to
  the YAML). The vendor fields, the atom, the YAML and the identity details hold
  what the document prints. `apply_vendor_details` follows the same rule, fills
  only address, phone and website, and runs only for an identity found through a
  registration (printed on the document or set in the folder's vendor config);
  a folder name hint or map coordinates choose parser hints and nothing else.
- **Identity details are voted.** `refresh_vendor_details` stores, per field,
  the most frequent printed value among the vendor atoms under the identity's
  vendor keys, plus the document being ingested; a tie keeps the stored value,
  then goes to the earliest document (one new misread never replaces a value
  an earlier document printed). An address is folded out of mixed scripts. An
  address is stored only while the documents agree on one branch
  (`alibi/normalizers/addresses.py`, `same_branch`: no different house numbers
  and every street word of the shorter address in the longer one; a shared
  number or city is not enough; strict on purpose): when a chain's documents print
  different branches, the stored address stays as it is (none is chosen by
  vote, and a stored address no document prints is not replaced by another
  branch's), while each document keeps its own address on the atom and fact. An
  email is never a website; a phone has at least six digits and is not one
  repeated digit.
- **Mixed-script look-alikes.** `fold_mixed_script_tokens`
  (`alibi/normalizers/scripts.py`) rewrites a word mixing Latin, Greek and
  Cyrillic look-alikes into the one script that can hold all its letters
  (Latin K and Y, Greek Π and Σ, Cyrillic Р and О become Greek ΚΥΠΡΟΣ); a word
  the line's own script can hold goes to that script (a Greek address stays
  Greek). Applied to vendor atom addresses and to the address stored on the
  identity. Names are not folded: they feed vendor keys.
- **Item respelling** (`suggest_item_correction`, `check_product_names`) is
  vendor-scoped: the target is a name that vendor's facts already carry on two
  or more rows, the printed name is one OCR typo of it in a single word
  (`is_item_typo_of`: same word count, one differing word of five letters or
  more and the same length in both spellings, every differing letter one OCR
  reads for the other such as o/c, f/r, v/y or a Latin letter for its Greek
  look-alike, one such letter, two from eight letters, a different final vowel
  alone does not count, no digits, no quantity/price text; TORTELLINI,
  TORTELLONI, BANANA and BANANAS are different products),
  the printed name is not itself already carried by the vendor, and a line with
  a `confirmed` list is never touched. CASH, HAZE and ALMO stay CASH, HAZE and
  ALMO next to CASHEW, HAZELNUTS and ALMONDS.
- **Misread Cypriot registration.** A Cypriot-shaped number that fails its check
  letter (or lost it) and is one OCR-confusable digit (0/6, 0/8, 1/7, 5/6, 3/8,
  2/7) from a registration an identity already holds marks the document
  `needs_review` (`find_registered_lookalike`, logged with the candidate), also
  when the held digits carry another check letter and when the misread number
  already has an identity of its own (a repeat of the misread). The number is
  never rewritten; the YAML or the owner decides.

The same ids reach collapse and correction through one helper,
`formation.registry_identity_ids` (`cloud_registry_ids` for a cloud's bundle
dicts): ingest scoring, `try_collapse` at ingest, `correction._try_recollapse`
(recollapse, reconcile, reextract, a manual move) and the correction-learning
features (`_record_correction_feature`) all see the same registry evidence. A
label slip the owner linked therefore collapses confirmed, also when the
cloud is recollapsed later, and no longer needs a VAT in its YAML that the
slip does not print.

## Receipt and slip pairing evidence

A receipt (basket) and its card slip print their own clocks and dates. Cloud
formation scores them by vendor, amount and date, then applies these rules.

- Same day: more than 20 minutes apart is two purchases, except the late
  window (`_same_payment_late`): one registration, the exact amount, the
  receipt prints a card payment of it, at most 45 minutes. The window ends when
  printed evidence puts the documents in two places (`_different_place`): map
  pins more than 500 m apart, or terminal or merchant ids that differ (both
  print one of at least 4 digits, zeros ignored, of the same width: ids of one
  acquirer share a format, and a receipt's numeric junk in these fields has
  another width). Addresses are not compared (a receipt prints the street, the
  slip the neighbourhood).
- A late pair scores below an in-window one, by 0.05 to 0.09 growing with the
  gap, and by 0.01 when both print the same auth code or card last4
  (`_late_penalty`). Of two look-alike receipts the nearer one wins; equal
  codes win over distance. A last4 that differs proves nothing: receipts often
  print a loyalty number.
- One calendar day apart: a slip at 08:31 does not pay a receipt at 08:38 the
  day before (two real purchases), a purchase across midnight pairs, and a day
  OCR misread by one pairs only with printed proof of one payment
  (`_misdated_pair`): the same real registration (exact, not fuzzy, not a
  `noid_` key), the same amount shown paid by card, the slip from 2 minutes
  before to 20 minutes after the receipt in clock terms, and both times with
  seconds at most 90 s apart, or the same auth code. The same card last4 is
  no proof (a habitual purchase on one card prints it every day). A different
  auth code on both ends it. The cloud still takes one document of each kind,
  so a habitual purchase whose own slip is already in is not re-paired, and a
  cloud refuses a receipt (or slip) of another day than one it already holds,
  unless both print the same instant to the second (one document scanned twice
  with its day misread; `_other_day_of_same_kind`). A pair without that proof stays split by design; `lt facts
  audit-pairs` lists such candidates (receipt-only and slip-only facts, same
  registration and amount, a day apart, within 20 minutes of the clock).
- Beyond tolerance: a receipt with a slip more than 1 day apart, or with a
  bank line more than 5, is vetoed (`_VETOED_CROSS_PAIRS`); vendor and amount
  alone no longer join them. Invoice with payment (weeks) is only weighted.
- Two names, one payment (`_same_instant_pair`): the vendor-name veto lapses
  when the amount is equal, the day is the same, both times print seconds at
  most 90 s apart, and the receipt shows a card payment of it; never against
  conflicting registrations, an owner-split identity or two different registry
  identities. The pair scores
  0.6, below any name match; with two such candidates the nearest wins only
  when it is 30 s nearer, else none is chosen.
- Collapse of such a fact: the date is the one most bundles print (the
  merchant's bundle on a tie, so it does not depend on database order), and a
  receipt and slip with different days, not explained by midnight, leave the
  fact `partial`.
- `find_tipped_slip_for_receipt`: a slip that printed a tip joined another
  shop's bill; when its own receipt (same registration, total plus the printed
  tip, no slip yet, the only such receipt) arrives, the slip moves to it
  (`correction.move_bundle(..., learn=False)`, no identity or learning side
  effect).

Remaining limits (no printed evidence separates them):

- Two receipts and two slips with the same amount inside 45 minutes and no
  card, auth or terminal evidence: arrival order and the gap decide, so the
  pairing can swap. Totals, counts and the set of payments stay right.
- Two branches of one company with the same cents, 20 to 45 minutes apart,
  with no pins and no terminal or merchant ids on both sides.
- A receipt and slip a day apart with equal amount, within 20 minutes of
  the clock, and no seconds or auth code: kept as two purchases and
  listed by `lt facts audit-pairs`.
- Annotations: a fact keeps one location pin (`annotations.store.
  SINGLE_VALUED_TYPES`); when two facts join, the newest pin stays and the
  other is logged. On re-ingest the owner's saved pin replaces the folder pin
  the re-ingest just wrote; of two saved pins the newest stays. An owner
  (`source='user'`) copy of an annotation the successor holds as `auto` turns
  that row's source to `user`. `find_duplicate_annotations` lists any target carrying the
  same annotation twice.
