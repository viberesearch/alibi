# United States receipts

How alibi reads receipts, checks, card slips, folios and online orders from the USA.
Code: `alibi/extraction/us_receipt.py` (layouts), `alibi/normalizers/jurisdiction.py`
(country), `alibi/normalizers/dates.py` (month-first dates). Tests: `tests/test_us_receipts.py`
on the synthetic corpus in `tests/us_corpus.py` (grocery, pharmacy, gas, restaurant check,
card slips, gratuity included, coffee with a printed tip, hotel folio, ride-share e-mail,
online invoice). The corpus was also rendered to images and read by Apple Vision; the
misreads it produced are covered in the tests (see Limits).

## Country, currency, date

| Rule | Detail |
|------|--------|
| Country US | A printed `City, ST 12345` (state code or state name, ZIP or ZIP+4), checked before any place name: Waterloo (IA), Girne Kebab (Houston) and `Canada Dry` are not Canada or North Cyprus. Codes that are also words or postcode prefixes (`DE`, `IN`, `OR`, `MA`, `ID`, `VA` ...) need the comma before them and a ZIP in the state's range (`Berlin, DE 10115` and `Milano, MI 20121` are not US). |
| Country US, weaker | With no state: a `(xxx) xxx-xxxx` phone with a US area code or a `$` price, plus one more of a `City, ST` line end and US wording (`SALES TAX`, `TIP`, `GRATUITY`, `BALANCE DUE`). Checked after every other country, and not when another currency or dollar is printed (EUR, `NZD`, `AUD`, `A$`, a GST tax line, `NSW 2000`, a `(0207)` trunk-prefix phone). |
| Canada wins | A province code with a postal code (`Toronto, ON M5H 1A1`), a Canadian area code, HST / QST / TPS / TVQ, a Canadian place name without a US address. `PST` after a clock time is a time zone. |
| Not US | A document printing EUR or another currency with no `$` price (`Berlin, DE 10115`); a `$` glued to a word (`pce$9.99`, an OCR misread of `€`). |
| Currency | `US` gives USD. EUR comes from the ECB rate through the existing FX service (`services/fx.py`, Frankfurter, historical per fact date). |
| Dates | Month first: `12/05/2026` is 5 December, `12/05/26` too, `Dec 18, 2026` is unambiguous. An impossible month-first date (`18/12/2026`) is read day first. The model path corrects a day-first reading from the text (`us_date_from_text`); a YAML date is never touched. |
| Times | AM/PM is applied on every path (`finalize_time`). |
| Trip context | A weak US document follows a US trip; a document printing a `$` price is not dragged to a Cypriot trip, and a euro one is not dragged to a US trip (`foreign_printed_currency`). |

## Amounts

Sales tax is added on top: items sum to the subtotal, subtotal + tax (+ tip) = total.

- Tax rows (`TAX 8.875% 1.42`, `STATE TAX 6.25%` + `CITY TAX 2.5%`, `Taxes & surcharges`) are
  not items. The tax is `tax` with `tax_type: sales_tax` and `tax_rate` (several rows: the
  rates add up; the printed `TOTAL TAX` wins). The tax atom is `sales_tax` with the rate.
- A flag after the price (`T`, `F`, `N`, Walmart's `X`, Costco's `A` / `B` / `E`) is dropped from the name. `T` items carry the
  document rate; when some item is `T`, `F` / `N` items are `exempt`.
- Aldi prints `FA` / `NB` flags and names the classes below (`B-Taxable @7.500% 0.01`): each
  item gets the rate of its class, the class amounts add up to the tax. A 5-7 digit article
  number is dropped from the names when at least 80% of the rows start with one.
- One misread digit in the tax is repaired (`Tax 5.44` for 6.44) only when the items sum to the
  subtotal, the total is printed at least twice and no printed tip, fee, donation or coupon
  explains the difference.
- Review and repair know about it: `cross_validate_receipt` and the fact status accept items
  that add up to the total less the tax; `reconcile_fact` subtracts the tax and a tip.
- Printed savings (`BOGO SAVINGS -3.50`, `COUPON 1.00-`) reduce the item above
  (`discount_amount`), as elsewhere. A deposit or fee (`CRV DEPOSIT`, bag fee, shipping and
  handling) is an item with category `adjustment > fee`, so the lines add up.

## Several checks on one bill

`Check #101 ... Subtotal 13.00 / Tax 1.07 / Total 14.07`, `Check #102 ... Total 16.24`, then
`Grand Total 30.31` (`_several_checks`): the items, subtotals and taxes of all checks are kept
and the total is the printed sum. It is read this way only when the items of every check add up
to its subtotal and a printed total or payment equals the sum of the checks. The same check
printed twice counts once.

## Units

`lb`, `oz`, `gal` map to kg and L through `comparable_unit_price` (a pound is 2.20462 per
kg). A weighed row (`1.27 lb @ 0.79/lb 1.00`, with or without the total, the name row before
it) gives quantity 1, `unit_quantity` 1.27 and the price per pound. `2 @ 3.99 7.98` gives
quantity 2. `SODA 12 FL OZ` becomes 354.9 ml (no new unit type); a bare `OZ` is a weight.
A gas receipt is one item: the grade, gallons, price per gallon, total (`GRADE SPEC-EXTRA`
gives `Fuel Spec-Extra`). A tare row under a weighed item is skipped.

## Tips and gratuity

| Printed | Result |
|---------|--------|
| Suggested-tip table (`18% $6.57 20% $7.30`, a header such as `Suggested Gratuity`, one percent per row) | Ignored: not an item, not a tip. |
| `Tip 2.00` row on a receipt whose total includes it | An item `Tip`, category `adjustment > tip`. |
| `Tip` row that the total does not include | Ignored (a suggestion). |
| `Gratuity Included (18%)`, service charge, auto gratuity | An item, category `adjustment`, subcategory `service` (as the KZ service charge); stored as `adjustment > service_charge`. |
| `Service (20.00%) 17.20` | The service charge item, as above. |
| Closed check: `Amount Tip Payment` columns, then the settled row | Total = the payment, the tip is an item `Tip`. |
| Card slip `TIP ____ TOTAL ____` | Total = the sale amount, no tip. |
| Card slip `TIP 7.50 TOTAL 47.01` | Total 47.01, the printed tip is the slip's `tip`. |

A restaurant check and the slip that pays it join one purchase through the existing tip rule
(`tip_between`): the fact total is the paid amount and the slip's tip is an item of the
purchase. This works when the slip prints only the restaurant name and the card block. A
dollar check that prints no payment of its own and the slip for exactly its total may print
up to 90 minutes apart (`_check_then_slip`; a slip two hours later is another purchase); a till receipt that prints its card
payment keeps the 20-minute window.

## Hotels, e-mail receipts, invoices

- Hotel folio: dated rows. Charges are items (one per night), occupancy tax rows are the
  tax, the card payment row is the total and its date (or the departure date) is the
  document date.
- E-mail receipts (ride share): total first, charges after it. `Your trip with RideCo` gives
  the vendor; tax, fee and tip rows follow the rules above.
- Online invoice: `name qty unit total` columns, `Shipping & Handling` is a fee item, `Order
  Total` is the amount, `Order #` is not an address.

## Vendor identity

No VAT in the USA. Identity is the name (clustering evidence only); store number, address and
an EIN, if printed, are evidence and never a VAT number. The prompts say so (`vendor_vat`
null).

A logo the OCR misread (`Hấbo` above `Harbor Raw Bar`) gives way to the name printed between it
and the street address, when the logo nearly matches the first word of that name (a stray letter
of no Western language lowers the bar). `Phở Hòa` above a tagline and `Best Buy` above `Best Buy
Union Square` stay. A check without a printed name keeps no vendor.

## Model prompts

The extraction and micro-prompt prompts no longer force VAT: `unit_price` is the price as
printed (VAT-inclusive only where the receipt includes VAT), US documents get a note (tax on
top, month-first dates, no VAT number, tip table is not a tip), and the micro-prompt merge
accepts items that add up to the total less the sales tax.

## Limits

- A card slip photographed in both copies (the unsigned copy and the tipped copy) joins its
  check in every order except when both slips are uploaded before the check: then the
  tipped slip stays a fact of its own (no items) beside the check and the unsigned copy.
  Merge or delete the extra one.
- A `$` price with one US wording cue (`TIP`) and nothing else is US: a Canadian receipt with no
  province, city or Canadian phone cannot be told from it.
- Two same-amount checks of one day within 90 minutes of one slip are paired by upload order.
- A discount on the whole order (`ORDER DISCOUNT`) or larger than the item above it is a
  negative row of its own (`adjustment`), not taken off the last item.
- A bare `OZ` on a drink (`Latte 16oz`) is read as a weight.
- Vision misreads that change a digit (`7.00` as `1.00`, `47.01` as `4/.01`, `TAX` as
  `TAX 7§`) are repaired only when one repair makes the lines add up (a `qty x price` total, a
  dropped trailing zero, `1b` for `lb`, Cyrillic look-alikes in a Latin word); other misreads
  leave the fact `needs_review`.
- A slip with no printed date has no day to join on.
- A photo of several checks that prints no sum of them keeps the first check only.
- A Canadian `25/11/26` with no other date on the slip is read as the later past date
  (25 November 2026), so a slip more than a year old may get the wrong year.

## Canada (round 9)

A Canadian receipt (`CA` by the rules above) goes through the same item and tax reader:

- Taxes added on top: `GST`, `HST`, `PST`, `QST`, in Quebec `TPS` and `TVQ`, also dotted
  (`H.S.T.`), when only an amount or a rate follows the label: `TPS REPORT BINDER 3.99` is an
  item and `T.P.S. 137730123 RT 0001` a registration. Several rows are summed; a block printed
  twice counts once when the subtotal and total show it (two checks on one bill each printing
  the same tax still add up).
- A receipt that prints a euro, a pound or a French TVA is not read this way, even when a bare
  `TPS` line made its country `CA`.
- `TVO` is a misread `TVQ`. `EXEMPLE SERVICE/TIP(15%)` rows are a suggested-tip table.
- Dates (`canadian_date`): terminals print the year first (`26/04/22` is 22 April 2026), tills
  mostly the month first (`04/05/2026` is 5 April), some the day first. An impossible or future
  reading is dropped, and another date printed on the document that has one reading only
  (`le 4 mai 2026`, `2026-05-04`) decides. A date the model misread is corrected from the text;
  a YAML date is never touched. A return-by or expiry date is no evidence.
- `ON, L7G 1A1`: a comma between province and postal code is accepted.
- A tax flag after the price is not part of the name: `$20.00 FP`, `$20.00FP` (Quebec), `$5.99 -HST`.
  `SOUS-TOTAL` is the subtotal; a count `1x` before a restaurant row is the quantity.
- `Total $10.00 / H.S.T. $1.30 / Sale Total $11.30`: a total printed after tax rows that is the
  earlier total plus those rows is the total, the earlier one the subtotal (`Balance Due $0.00`
  or `Total with tip` is not).
- A dollar card slip (`AMOUNT $66.67 / TIP $10.00 / TOTAL $76.67`) is a payment confirmation
  in any country, and `AUTH #` and `APPROUVEE` count as slip evidence, so a Quebec terminal
  that prints no country is still a slip.
- A bare `$` as the currency is the dollar of the document's country (`CAD` on a Canadian
  slip), so a Canadian slip pays its CAD bill; elsewhere it stays `USD`.
