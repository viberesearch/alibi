"""Synthetic US documents as OCR text, for the US receipt tests.

Generic vendor names and fictional addresses/phones only (the 555-01xx range is
reserved for fiction). Each entry is the text an OCR engine (Apple Vision rows
or glm-ocr) would return for the document; ``DOCS`` also lists the type and the
expected figures the tests check. Arithmetic is exact: items sum to the
subtotal, subtotal + tax (+ tip) = total.
"""

from __future__ import annotations

from typing import Any

GROCERY = """\
CORNER MARKET
123 Main St
Springfield, IL 62701
(217) 555-0142
Store #0142  Reg 03  Trans 4471
12/05/2026 03:47 PM
Cashier: Maria L.
GROCERY
ORGANIC BANANAS F
1.27 lb @ 0.79/lb 1.00
WHOLE MILK 1 GAL F 4.29
EGGS LARGE 12 CT F 3.49
GREEK YOGURT 32 OZ F
2 @ 3.99 7.98
CHEDDAR SHARP 8 OZ F
2 @ 3.50 7.00
BOGO SAVINGS -3.50
PAPER TOWELS 6 RL T 9.99
SPARKLING WATER 12PK T 5.99
CRV DEPOSIT N 0.60
CHICKEN BREAST F
2.31 lb @ 2.99/lb 6.91
BREAD WHEAT F 3.29
SUBTOTAL 47.04
TAX 8.875% 1.42
TOTAL 48.46
BALANCE DUE 48.46
VISA ************4242
AUTH CODE: 084512
Entry: CHIP  Ref# 003412
CHANGE 0.00
THANK YOU FOR SHOPPING AT CORNER MARKET
"""

GROCERY_CASH = """\
CORNER MARKET
123 Main St
Springfield, IL 62701
(217) 555-0142
12/05/26 9:15 AM
Cashier: Maria L.
BANANAS 1.27 lb @ 0.79/lb 1.00 F
WHOLE MILK 1 GAL 4.29 F
PAPER TOWELS 6 RL 9.99 T
SUBTOTAL 15.28
TAX 8.875% 0.89
TOTAL 16.17
CASH 20.00
CHANGE 3.83
"""

PHARMACY = """\
HEALTHWAY PHARMACY
900 Elm St
Austin, TX 78701-2345
(512) 555-0199
12/18/2026 11:02 AM
RX# 1234567 ATORVASTATIN 20MG 30 TAB 10.00
IBUPROFEN 200MG 100 CT T 8.49
VITAMIN D3 2000IU 90CT T 11.99
SUBTOTAL 30.48
TAX 8.25% 1.69
TOTAL 32.17
MASTERCARD XXXXXXXXXXXX5100
APPROVAL CODE: 771203
"""

GAS = """\
QUICKFUEL #2214
1500 Highway 66
Albuquerque, NM 87102
(505) 555-0121
Dec 18, 2026 6:21 PM
PUMP # 4
REGULAR UNLEADED
GALLONS 12.345
PRICE/GAL $3.459
FUEL TOTAL $42.70
TOTAL $42.70
DEBIT ************8821
AUTH: 553120
"""

RESTAURANT_CHECK = """\
MAIN ST DINER
415 Main St
Springfield, IL 62701
(217) 555-0188
Check #1043
Server: Jamie  Table 12  Guests: 2
12/05/2026 07:12 PM
1 Cheeseburger Deluxe 14.50
1 Caesar Salad 9.25
2 Iced Tea 6.00
1 Apple Pie 6.75
SUBTOTAL 36.50
TAX (8.25%) 3.01
TOTAL 39.51
Suggested Gratuity
18% $6.57 20% $7.30 22% $8.03
Thank you for dining with us!
"""

SLIP_BLANK_TIP = """\
MAIN ST DINER
415 Main St
Springfield, IL 62701
12/05/2026 07:48 PM
VISA ************4242
Card Type: VISA Entry: CHIP
AUTH CODE: 084512
Ref #: 003412
SALE
Amount: $39.51
TIP ________
TOTAL ________
X ____________________
Customer Copy
"""

SLIP_FILLED_TIP = """\
MAIN ST DINER
415 Main St
Springfield, IL 62701
12/05/2026 07:48 PM
VISA ************4242
Card Type: VISA Entry: CHIP
AUTH CODE: 084512
Ref #: 003412
SALE
Amount: $39.51
TIP 7.50
TOTAL 47.01
Customer Copy
"""

# Only the restaurant name, the clock and the card block: no address, no phone.
SLIP_MINIMAL = """\
MAIN ST DINER
12/05/26 07:49 PM
VISA ************4242
AUTH CODE: 084512
SALE $39.51
Tip: $7.50
Total: $47.01
"""

GRATUITY_INCLUDED = """\
HARBOR GRILL
77 Pier Ave
Boston, MA 02110
(617) 555-0150
Check #2210 Server: Alex Table 8 Guests: 8
12/18/2026 08:30 PM
4 Entree 112.00
4 Entree 98.00
SUBTOTAL 210.00
TAX 17.33
Gratuity Included (18%) 37.80
TOTAL 265.13
VISA ************4242
AUTH CODE: 120045
"""

COFFEE_TIP = """\
BEAN & LEAF COFFEE
88 Oak Ave
Seattle, WA 98101
(206) 555-0173
12/18/26 8:15 AM
Order #57
1 Latte 16oz 5.25
1 Blueberry Muffin 3.50
Subtotal 8.75
Tax 0.90
Tip 2.00
Total 11.65
VISA ************1111
AUTH 998877
"""

HOTEL = """\
RIVERSIDE INN & SUITES
200 River Rd
Chicago, IL 60601
(312) 555-0166
GUEST FOLIO
Guest: Doe, John  Room: 412
Arrival: 12/14/2026  Departure: 12/17/2026
Folio #88231
Date Description Charges Credits
12/14/2026 Room Charge 149.00
12/14/2026 Occupancy Tax 22.35
12/15/2026 Room Charge 149.00
12/15/2026 Occupancy Tax 22.35
12/15/2026 Parking 30.00
12/16/2026 Room Charge 149.00
12/16/2026 Occupancy Tax 22.35
12/17/2026 VISA ************4242 544.05
Balance 0.00
"""

RIDESHARE_EMAIL = """\
Your Friday evening trip with RideCo
Thanks for riding, John
Total $23.47
Dec 18, 2026
Trip fare $15.20
Booking fee $2.35
Taxes & surcharges $1.92
Tip $4.00
Payments
Visa ****4242 Dec 18, 2026 6:42 PM $23.47
Pickup 6:12 PM 350 5th Ave, New York, NY 10118
Drop-off 6:42 PM 1 Penn Plaza, New York, NY 10119
"""

ONLINE_INVOICE = """\
BLUEBIRD SUPPLY CO.
Invoice
Order #: 112-4455667-2233445
Order Date: December 12, 2026
Invoice #: INV-0099812
Ship To:
John Doe
123 Main St Apt 4B
Springfield, IL 62701-1234
Item Qty Unit Price Total
Wireless Mouse 1 24.99 24.99
USB-C Cable 2m 2 9.50 19.00
Subtotal 43.99
Shipping & Handling 5.99
Sales Tax (6.25%) 2.75
Order Total $52.73
Paid by Visa ending in 4242
"""

CANADA = """\
NORTH STAR CAFE
20 King St W
Toronto, ON M5H 1A1
(416) 555-0133
12/05/2026 1:15 PM
1 Coffee 3.00
1 Bagel 4.00
SUBTOTAL 7.00
HST 13% 0.91
TOTAL $7.91
"""

# A US receipt with timezone words and a drink brand that look Canadian.
US_LOOKALIKE = """\
LAKESIDE LIQUOR & MART
12 Shore Dr
Waterloo, IA 50701
(319) 555-0117
12/05/2026 4:20 PM PST
CANADA DRY GINGER ALE 2L T 2.49
SUBTOTAL 2.49
TAX 7% 0.17
TOTAL $2.66
"""

DOCS: dict[str, dict[str, Any]] = {
    "grocery": {
        "text": GROCERY,
        "doc_type": "receipt",
        "date": "2026-12-05",
        "time": "15:47",
        "total": 48.46,
        "subtotal": 47.04,
        "tax": 1.42,
    },
    "grocery_cash": {
        "text": GROCERY_CASH,
        "doc_type": "receipt",
        "date": "2026-12-05",
        "time": "09:15",
        "total": 16.17,
        "subtotal": 15.28,
        "tax": 0.89,
    },
    "pharmacy": {
        "text": PHARMACY,
        "doc_type": "receipt",
        "date": "2026-12-18",
        "time": "11:02",
        "total": 32.17,
        "subtotal": 30.48,
        "tax": 1.69,
    },
    "gas": {
        "text": GAS,
        "doc_type": "receipt",
        "date": "2026-12-18",
        "time": "18:21",
        "total": 42.70,
    },
    "restaurant_check": {
        "text": RESTAURANT_CHECK,
        "doc_type": "receipt",
        "date": "2026-12-05",
        "time": "19:12",
        "total": 39.51,
        "subtotal": 36.50,
        "tax": 3.01,
    },
    "gratuity_included": {
        "text": GRATUITY_INCLUDED,
        "doc_type": "receipt",
        "date": "2026-12-18",
        "time": "20:30",
        "total": 265.13,
        "subtotal": 210.00,
        "tax": 17.33,
    },
    "coffee_tip": {
        "text": COFFEE_TIP,
        "doc_type": "receipt",
        "date": "2026-12-18",
        "time": "08:15",
        "total": 11.65,
        "subtotal": 8.75,
        "tax": 0.90,
    },
    "hotel": {
        "text": HOTEL,
        "doc_type": "receipt",
        "date": "2026-12-17",
        "total": 544.05,
    },
    "rideshare": {
        "text": RIDESHARE_EMAIL,
        "doc_type": "receipt",
        "date": "2026-12-18",
        "time": "18:42",
        "total": 23.47,
        "tax": 1.92,
    },
    "online_invoice": {
        "text": ONLINE_INVOICE,
        "doc_type": "invoice",
        "date": "2026-12-12",
        "total": 52.73,
        "tax": 2.75,
    },
}
