"""Jurisdiction inference: derive the transaction's country, canonical currency,
and tax regime from an extraction dict (address, language, currency cues, tax
terms, VAT-number format).

This is the single source of truth for country/currency disambiguation so the
logic is not scattered across the currency / tax / language normalizers. It is
applied once, post-extraction, before atoms are parsed (see
``ProcessingPipeline._fill_locale_gaps``).

Why this exists: the symbol-first currency heuristic maps a bare ``$`` to USD,
so a Canadian receipt (CAD) was recorded as USD; and Northern-Cyprus receipts
print the same total in Turkish Lira + EUR + USD, but the canonical amount is
always the Lira. Reading the jurisdiction first lets us resolve these correctly.

Jurisdiction codes are ISO 3166-1 alpha-2 where one exists, plus the sentinel
``CY-NORTH`` for the Turkish Republic of Northern Cyprus (TRNC), which has no
ISO code but a distinct currency (TRY) and tax regime (KDV) from the Republic
of Cyprus (CY / EUR / VAT-ΦΠΑ).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

from alibi.normalizers.tax_ids import afm_valid, eu_vat_country

logger = logging.getLogger(__name__)

# --- Jurisdiction -> canonical currency (ISO 4217) --------------------------
JURISDICTION_CURRENCY: dict[str, str] = {
    "CY": "EUR",  # Republic of Cyprus
    "CY-NORTH": "TRY",  # Northern Cyprus (TRNC) — Turkish Lira
    "AT": "EUR",  # Austria
    "DE": "EUR",
    "GR": "EUR",
    "FR": "EUR",
    "IT": "EUR",
    "ES": "EUR",
    "TR": "TRY",  # Turkey
    "CA": "CAD",  # Canada
    "US": "USD",
    "GB": "GBP",
    "RU": "RUB",
    "KZ": "KZT",  # Kazakhstan — tenge
    "LT": "EUR",  # Lithuania
    "PL": "PLN",  # Poland — złoty
    "GE": "GEL",  # Georgia — lari
}

# --- Jurisdiction -> tax regime keyword (informational) ---------------------
JURISDICTION_TAX_REGIME: dict[str, str] = {
    "CY": "vat",
    "CY-NORTH": "vat",  # KDV is a VAT
    "AT": "vat",
    "DE": "vat",
    "GR": "vat",
    "TR": "vat",
    "IT": "vat",
    "RU": "vat",  # НДС is a VAT
    "KZ": "vat",  # НДС / ҚҚС
    "CA": "sales_tax",  # GST/HST/PST
    "US": "sales_tax",
    "GB": "vat",
}

# Place / signal tokens (matched uppercase, accent-folded). Word-boundaried at
# use so short tokens like "TL" don't hit substrings.
_NORTH_CYPRUS_TOKENS = (
    "KKTC",
    "K.K.T.C",
    "KUZEY KIBRIS",
    "LEFKOSA",  # Lefkoşa (accent-folded)
    "GIRNE",
    "MAGUSA",
    "GAZIMAGUSA",
    "GUZELYURT",
    "ISKELE",
    "LEFKE",
    # Northern-Cyprus villages / districts (improve recall where no city shows)
    "KAPLICA",
    "KARPAZ",
    "DIPKARPAZ",
    "BAFRA",
    "ESENTEPE",
    "CATALKOY",
    "ALSANCAK",
    "LAPTA",
    "TATLISU",
    "BOGAZ",
    "YENIBOGAZICI",
)
# Strong Canada signals: provinces & cities (bare "CANADA" handled separately
# because drink brands like "Canada Dry" / "Canadian Club" trip it falsely).
_CANADA_PLACES = (
    "ONTARIO",
    "QUEBEC",
    "BRITISH COLUMBIA",
    "ALBERTA",
    "MANITOBA",
    "SASKATCHEWAN",
    "NOVA SCOTIA",
    "TORONTO",
    "MONTREAL",
    "VANCOUVER",
    "OTTAWA",
    "GUELPH",
    "CALGARY",
    "EDMONTON",
    "WINNIPEG",
    "HALIFAX",
    "WATERLOO",
    "KITCHENER",
)
# Brand/product phrases containing "Canada"/"Canadian" that are NOT a location.
_CANADA_BRAND_NOISE = (
    "CANADA DRY",
    "AIR CANADA",
    "CANADIAN CLUB",
    "CANADA GOOSE",
    "CANADA POST",
)
_AUSTRIA_TOKENS = (
    "AUSTRIA",
    "OSTERREICH",  # Österreich (accent-folded)
    "WIEN",
    "GRAZ",
    "LINZ",
    "SALZBURG",
    "INNSBRUCK",
    "KLAGENFURT",
    "VILLACH",
    "WELS",
)
# Other European jurisdictions seen in travel batches. Matched against the
# accent-folded blob; the national VAT-id formats are strong on their own.
_LITHUANIA_TOKENS = (
    "LIETUVA",
    "LITHUANIA",
    "VILNIUS",
    "KAUNAS",
    "KLAIPEDA",
    "SIAULIAI",
    "PANEVEZYS",
    "PALANGA",
    "TRAKAI",
    "NIDA",
)
_LT_VAT_RE = re.compile(r"(?<![A-Z0-9])LT\s?\d{9}(?:\d{3})?(?![A-Z0-9])")
_LT_PVM_RE = re.compile(r"(?<![A-Z0-9])PVM(?![A-Z0-9])")  # Lithuanian VAT
# Polish cities are place evidence like any other. The country names POLSKA /
# POLAND also occur in product names ("Sour Cream Polska") and brands, so they
# count only when no Cyprus cue is printed (see infer_jurisdiction_with_basis).
_POLAND_CITY_TOKENS = (
    "WARSZAWA",
    "KRAKOW",
    "GDANSK",
    "WROCLAW",
    "POZNAN",
    "LODZ",
    "KATOWICE",
    "SZCZECIN",
    "GDYNIA",
    "SOPOT",
    "ZAKOPANE",
)
_POLAND_NAME_TOKENS = ("POLSKA", "POLAND")
# NIP tax id / PTU (Polish VAT) / "PARAGON FISKALNY" are Poland-only.
_PL_CUES_RE = re.compile(
    r"(?<![A-Z0-9])(?:NIP|PTU|PARAGON FISKALNY|PLN)(?![A-Z0-9])"
    r"|\d[\d\s.,]*\s?ZL(?![A-Z0-9])"  # "12,50 zł" -- bare ZL is too noisy
)
_GERMANY_TOKENS = (
    "DEUTSCHLAND",
    "GERMANY",
    "BERLIN",
    "MUNCHEN",
    "HAMBURG",
    "KOLN",
    "STUTTGART",
    "DUSSELDORF",
    "LEIPZIG",
    "DRESDEN",
    "NURNBERG",
)
_DE_VAT_RE = re.compile(r"(?<![A-Z0-9])DE\s?\d{9}(?![A-Z0-9])")
_GEORGIA_TOKENS = ("GEORGIA", "SAKARTVELO", "TBILISI", "BATUMI", "KUTAISI")
_GEL_CUES = ("₾", "ლარი")  # plus the word GEL (see _has_gel_cue)
_GEORGIAN_RE = re.compile(r"[\u10A0-\u10FF]")  # Georgian script

# Italy. City names count only as the vendor's own place (a "Roma pizza" in
# Limassol is Cyprus); the cues below are Italian-only fiscal wording.
_ITALY_PLACES = (
    "FIUMICINO",
    "ROMA",
    "MILANO",
    "LINATE",
    "MALPENSA",
    "NAPOLI",
    "VENEZIA",
    "FIRENZE",
    "ITALIA",
    "ITALY",
)
# (An IT-prefixed VAT number is read later, after the place rules, in step 5a.)
_IT_CUES_RE = re.compile(
    r"(?<![A-Z0-9])P\.?\s?IVA\s*[:.]?\s*(?:IT\s?)?\d{11}(?!\d)"
    r"|DOCUMENTO COMMERCIALE|TOTALE COMPLESSIVO"
)

# Greece. The AFM (tax id) is printed as nine digits under the label ΑΦΜ, with
# no EL prefix; OCR mixes Greek, Latin and Cyrillic look-alikes in the label.
_AFM_LABEL_RE = re.compile(
    r"(?<![A-Z\u0391-\u03a9\u0410-\u042f])"
    r"(?:[\u0391A\u0410]\.?\s?[\u03a6\u0424]\.?\s?[\u039cM\u041c]|AFM|A\.F\.M)"
    r"\.?\s*[:.\-]?\s*(?:EL|GR)?\s?(\d{9})(?!\d)"
)
_GREECE_PLACES = (
    "ATHENS",
    "ATHINA",
    "ATHINAI",
    "THESSALONIKI",
    "PIRAEUS",
    "PEIRAIAS",
    "HERAKLION",
    "IRAKLIO",
    "RHODES",
    "RODOS",
    "KERKYRA",
    "MYKONOS",
    "CHANIA",
    "PATRAS",
    "VOLOS",
    "ΑΘΗΝΑ",
    "ΑΘΗΝΑΙ",
    "ΘΕΣΣΑΛΟΝΙΚΗ",
    "ΠΕΙΡΑΙΑΣ",
    "ΗΡΑΚΛΕΙΟ",
    "ΡΟΔΟΣ",
    "ΚΕΡΚΥΡΑ",
    "ΜΥΚΟΝΟΣ",
    "ΧΑΝΙΑ",
    "ΠΑΤΡΑ",
    "ΒΟΛΟΣ",
)
_GREECE_COUNTRY_NAMES = ("GREECE", "HELLAS", "ΕΛΛΑΔΑ", "ΕΛΛΑΣ")
_GREEK_POSTCODE_RE = re.compile(r"(?<!\d)\d{3}\s?\d{2}(?!\d)")
# Greek VAT rates 24/13/6; Cyprus uses 19/9/5/3. 24 alone or 13 with 6 is Greek.
_GR_RATE_RE = re.compile(r"(?<![\d,.])(24|13|6)\s?[,.]\s?00\s?%")
# A Cyprus-only rate (Greece has no 19, 5 or 3 percent band; 9 is also Greek).
_CY_RATE_RE = re.compile(r"(?<![\d,.])(19|5|3)(?:\s?[,.]\s?00)?\s?%")

# Mainland-Turkey tokens. "TURKEY" (the poultry product) and "ADANA" (a kebab
# style) are deliberately excluded — they appear as food items on non-Turkish
# receipts. "TÜRKİYE" (accent-folded TURKIYE) is the country, not the bird.
_TURKEY_TOKENS = (
    "TURKIYE",
    "ISTANBUL",
    "ANKARA",
    "IZMIR",
    "BURSA",
    "ANTALYA",
    "KONYA",
)
_CYPRUS_TOKENS = (
    "CYPRUS",
    "KYPROS",  # ΚΥΠΡΟΣ (accent-folded transliteration not used; Greek handled below)
    "LIMASSOL",
    "LEMESOS",
    "NICOSIA",
    "LEFKOSIA",
    "LARNACA",
    "LARNAKA",
    "PAPHOS",
    "PAFOS",
    "PARALIMNI",
    "AYIA NAPA",
    "STROVOLOS",
    "ENGOMI",
    "AGLANTZIA",
    # Limassol district and other places named on receipts without the city
    "GERMASOGEIA",
    "GERMASOGIA",
    "YERMASOGEIA",
    "YERMASOYIA",
    "MESA GEITONIA",
    "KATO POLEMIDIA",
    "POLEMIDIA",
    "MOUTTAGIAKA",
    "AGIOS TYCHONAS",
    "AYIOS TYCHONAS",
    "PROTARAS",
    "DHEKELIA",
)
# Names that also exist in Greece: Cyprus only when followed or preceded by a
# four-digit Cypriot postal code (Greek codes have five digits).
_CYPRUS_AMBIGUOUS_NAMES = (
    "AGIOS ATHANASIOS",
    "AYIOS ATHANASIOS",
    "AGIOS ATHANASSIOS",
    "EPISKOPI",
    "PYRGOS",
    "ARADIPPOU",
)
_CYPRUS_AMBIGUOUS_RE = re.compile(
    r"(?<![A-Z0-9])(?:"
    + "|".join(re.escape(n) for n in _CYPRUS_AMBIGUOUS_NAMES)
    + r")[\s,.\-]*(?:CY[\s\-]*)?\d{4}(?!\d)"
    r"|(?<!\d)\d{4}[\s,.\-]+(?:"
    + "|".join(re.escape(n) for n in _CYPRUS_AMBIGUOUS_NAMES)
    + r")(?![A-Z0-9])"
)
# Greek-script Cyprus place names (matched as-is, uppercased)
_CYPRUS_TOKENS_GREEK = (
    "ΚΥΠΡΟΣ",
    "ΛΕΜΕΣΟΣ",
    "ΛΕΥΚΩΣΙΑ",
    "ΛΑΡΝΑΚΑ",
    "ΠΑΦΟΣ",
)

# Russia place names. Latin forms are matched against the folded blob; Cyrillic
# forms are matched as-is against the raw uppercased text (like the Greek set).
_RUSSIA_TOKENS = (
    "RUSSIA",
    "MOSCOW",
    "MOSKVA",
    "SAINT PETERSBURG",
    "ST PETERSBURG",
    "PETERSBURG",
    "NOVOSIBIRSK",
    "YEKATERINBURG",
    "KAZAN",
    "ROSSIYA",
)
_RUSSIA_TOKENS_CYRILLIC = (
    "РОССИЯ",
    "МОСКВА",
    "САНКТ-ПЕТЕРБУРГ",
    "ПЕТЕРБУРГ",
    "НОВОСИБИРСК",
    "ЕКАТЕРИНБУРГ",
    "КАЗАНЬ",
)

# Kazakhstan. Russian-language KZ receipts share НДС, ИНН and Cyrillic script
# with Russia, so KZ must be decided from KZ-only signals and checked BEFORE
# the Russia rules. Cyrillic place names are word-boundaried (Unicode \w)
# because e.g. "СЕМЕЙ" is a prefix of the common word "СЕМЕЙНЫЙ".
_KAZAKHSTAN_TOKENS = (
    "KAZAKHSTAN",
    "QAZAQSTAN",
    "ALMATY",
    "ASTANA",
    "SHYMKENT",
    "KARAGANDA",
    "AKTOBE",
    "AKTAU",
    "ATYRAU",
    "PAVLODAR",
    "KOSTANAY",
    "TURKESTAN",
    "KOKSHETAU",
    "TALDYKORGAN",
    "KYZYLORDA",
    "OSKEMEN",
    "UST-KAMENOGORSK",
    "BURABAY",
)
_KAZAKHSTAN_TOKENS_CYRILLIC = (
    "КАЗАХСТАН",
    "ҚАЗАҚСТАН",
    "АЛМАТЫ",
    "АСТАНА",
    "НУР-СУЛТАН",
    "ШЫМКЕНТ",
    "КАРАГАНДА",
    "ҚАРАҒАНДЫ",
    "АКТОБЕ",
    "АҚТӨБЕ",
    "АКТАУ",
    "АҚТАУ",
    "АТЫРАУ",
    "ПАВЛОДАР",
    "КОСТАНАЙ",
    "ҚОСТАНАЙ",
    "ТАРАЗ",
    "УРАЛЬСК",
    "СЕМЕЙ",
    "ТУРКЕСТАН",
    "ТҮРКІСТАН",
    "КОКШЕТАУ",
    "КӨКШЕТАУ",
    "ТАЛДЫКОРГАН",
    "КЫЗЫЛОРДА",
    "ҚЫЗЫЛОРДА",
    "ПЕТРОПАВЛОВСК",
    "УСТЬ-КАМЕНОГОРСК",
    "ӨСКЕМЕН",
    "ЭКИБАСТУЗ",
    "БУРАБАЙ",
)
# Tenge cues: symbol, the word (indeclinable; Kazakh spelling ТЕҢГЕ), the ISO
# code, and "тг" only when printed next to an amount ("1 500 тг").
_KZT_CUES = ("₸", "ТЕНГЕ", "ТЕҢГЕ", "KZT")
_TG_AMOUNT_RE = re.compile(r"\d[\d\s.,]*\s?ТГ\.?(?!\w)")
# KZ-only identifiers: БИН/ИИН (Russian) and БСН/ЖСН (Kazakh) business and
# individual numbers, КГД (State Revenue Committee, printed as "Код ККМ КГД"),
# and the .kz domains of fiscal data operators / banks (consumer.oofd.kz,
# kaspi.kz, ...). Russia uses ИНН, which KZ receipts also print, so ИНН is
# deliberately NOT a signal for either country.
_KZ_ID_RE = re.compile(r"(?<!\w)(?:БИН|ИИН|БСН|ЖСН|КГД)(?!\w)")
_KZ_DOMAIN_RE = re.compile(r"(?<![A-Z0-9])[A-Z0-9-]+\.KZ(?![A-Z0-9])")
# Letters that exist in Kazakh but not in Russian (І is shared with
# Ukrainian/Belarusian, so it is left out).
_KAZAKH_LETTERS = frozenset("ӘҒҚҢӨҰҮҺ")
# Russia-only cues used to keep a genuinely Russian receipt that happens to
# mention a KZ word out of KZ: the rouble, the Federal Tax Service and its
# site, and ККТ (Russia's current term; KZ prints ККМ).
_RU_ONLY_RE = re.compile(r"(?<!\w)(?:ФНС|ККТ|NALOG\.GOV\.RU|NALOG\.RU)(?!\w)")

# Canada-specific tax-term cues. HST/PST/QST and French-Canadian TPS/TVQ are
# unambiguous. Bare "GST" is excluded because on restaurant POS slips it
# abbreviates "GUESTS" ("GST 2"); a real GST *tax* line (followed by a percent
# or money amount) is matched separately by _CANADA_GST_RE below.
_CANADA_TAX = ("HST", "PST", "QST", "TPS", "TVQ")
_CANADA_GST_RE = re.compile(r"\bGST\b\s*[:#]?\s*(?:\d+[.,]\d|\$|\d+\s*%)")
# A US time zone after a clock ("4:20 PM PST") is not the Canadian tax PST.
_TIME_ZONE_RE = re.compile(r"(?<=[\dM])\s+[PMCE][SD]T(?![A-Z0-9])")
# A Canadian address: province code and postal code (letter-digit-letter
# digit-letter-digit). A US ZIP is digits only, so the two never collide.
_CA_PROVINCES = "ON|QC|BC|AB|MB|SK|NS|NB|NL|PE|YT|NT|NU"
_CA_POSTAL_RE = re.compile(
    rf"(?<![A-Z0-9])(?:{_CA_PROVINCES})\.?,?\s+[A-Z]\d[A-Z]\s?\d[A-Z]\d(?![A-Z0-9])"
)
_CA_AREA_CODES = frozenset(
    "204 226 236 249 250 263 289 306 343 354 365 367 368 382 403 416 418 431 437 "
    "438 450 468 474 506 514 519 548 579 581 584 587 604 613 639 647 672 683 705 "
    "709 742 753 778 780 782 807 819 825 867 873 902 905 942".split()
)

# United States: "City, ST 12345" (state code and ZIP, optionally ZIP+4) is the
# strong signal. State codes that are also a common word or another country's
# postcode prefix (DE, MA, ID, VA, IN, OR ...) need the comma before them.
_US_STATES_PLAIN = (
    "AK AZ CA CT FL GA IL IA KS KY MN MO MT NE NV NH NJ NM NY NC ND SC SD TN TX UT "
    "VT WA WV WI WY DC"
).split()
_US_STATES_COMMA = "AL AR CO DE HI ID IN LA MA MD ME MI MS OH OK OR PA RI VA PR".split()
_ZIP = r"\d{5}(?:-\d{4})?(?![\d-])"
_US_STATE_ZIP_RE = re.compile(
    rf"(?:[A-Z]{{3}}[A-Z .'-]*,?[ \t]+(?:{'|'.join(_US_STATES_PLAIN)})\.?"
    rf"|,[ \t]*(?:{'|'.join(_US_STATES_COMMA)})\.?)[ \t]+{_ZIP}"
)
_US_STATE_NAMES = (
    "ALABAMA|ALASKA|ARIZONA|ARKANSAS|CALIFORNIA|COLORADO|CONNECTICUT|DELAWARE|"
    "FLORIDA|GEORGIA|HAWAII|IDAHO|ILLINOIS|INDIANA|IOWA|KANSAS|KENTUCKY|LOUISIANA|"
    "MAINE|MARYLAND|MASSACHUSETTS|MICHIGAN|MINNESOTA|MISSISSIPPI|MISSOURI|MONTANA|"
    "NEBRASKA|NEVADA|NEW HAMPSHIRE|NEW JERSEY|NEW MEXICO|NEW YORK|NORTH CAROLINA|"
    "NORTH DAKOTA|OHIO|OKLAHOMA|OREGON|PENNSYLVANIA|RHODE ISLAND|SOUTH CAROLINA|"
    "SOUTH DAKOTA|TENNESSEE|TEXAS|UTAH|VERMONT|VIRGINIA|WASHINGTON|WEST VIRGINIA|"
    "WISCONSIN|WYOMING"
)
_US_STATE_NAME_ZIP_RE = re.compile(rf"(?<![A-Z])(?:{_US_STATE_NAMES})[ \t]+{_ZIP}")
_US_PHONE_RE = re.compile(
    r"(?<![\d-])(?:\(([2-9]\d{2})\)\s?|([2-9]\d{2})[-.\s])[2-9]\d{2}[-.\s]\d{4}(?!\d)"
)
_US_CITY_STATE_END_RE = re.compile(
    rf",\s*(?:{'|'.join(_US_STATES_PLAIN + _US_STATES_COMMA)})\.?\s*$", re.MULTILINE
)
# ZIP prefixes (first three digits) of the states whose code is also a word, an
# ISO country code or a postcode prefix elsewhere ("Berlin, DE 10115", "Milano,
# MI 20121"): a ZIP outside the state's range is not a US address.
_ZIP3_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "AL": ((350, 369),),
    "AR": ((716, 729), (755, 755)),
    "CO": ((800, 816),),
    "DE": ((197, 199),),
    "HI": ((967, 968),),
    "ID": ((832, 838),),
    "IN": ((460, 479),),
    "LA": ((700, 714),),
    "MA": ((10, 27), (55, 55)),
    "MD": ((206, 219),),
    "ME": ((39, 49),),
    "MI": ((480, 499),),
    "MS": ((386, 397),),
    "OH": ((430, 459),),
    "OK": ((730, 731), (734, 749)),
    "OR": ((970, 979),),
    "PA": ((150, 196),),
    "PR": ((6, 9),),
    "RI": ((28, 29),),
    "VA": ((201, 201), (220, 246)),
}
_STATE_ZIP_TAIL_RE = re.compile(r"([A-Z]{2})\.?[ \t]+(\d{3})\d{2}(?:-\d{4})?$")
# A dollar price. A "$" glued to a word ("pce$9.99") is an OCR misread of "€".
_DOLLAR_PRICE_RE = re.compile(r"(?<![A-Z0-9])\$\s?\d|\d\s?\$(?![A-Z0-9])")
_US_TEXT_CUES_RE = re.compile(
    r"(?<![A-Z0-9])(?:SALES\s+TAX|BALANCE\s+DUE|GRATUITY|TIP|SUGGESTED\s+TIP)"
    r"(?![A-Z0-9])"
)

# Strong Turkish-Lira currency cues (always count). Bare ISO "TRY" is excluded
# (homograph of English "try"); "TL" is handled separately because alone it is
# noisy -- it only counts when printed next to an amount ("250 TL" / "TL 250").
_TRY_CUES = ("₺", "KDV", "TURK LIRASI")
_TL_AMOUNT_RE = re.compile(
    r"(?<![A-Z0-9])(?:\d[\d.,]*\s*TL|TL\s*[:=]?\s*\d)(?![A-Z0-9])"
)

_ATU_VAT_RE = re.compile(r"\bATU\s?\d{8}\b")  # Austrian UID
# Greek VAT marker ΦΠΑ, tolerant of Latin/Greek OCR glyph mixing (Φ/F, Π/P,
# Α/A). Printed in both Cyprus and Greece, so on its own it is a Cyprus
# fallback signal; the Greek cues of step 4c are tested first.
_FPA_RE = re.compile(r"[ΦF][ΠP][AΑ]")
_GREEK_RE = re.compile(r"[Α-Ωα-ω]")  # Greek script presence
# OCR may read a Greek receipt in Cyrillic and Latin look-alikes ("АР. ФПА",
# "УПЕРАГОРА"): folded back to Greek, the Cyprus markers can be found.
_FOLDED_FPA_RE = re.compile(r"(?<![Α-Ω])ΦΠΑ(?![Α-Ω])")
_TO_GREEK = str.maketrans(
    "АВГДЕКЛМНОПРСТУФХІABEHIKMNOPTXYZ",
    "ΑΒΓΔΕΚΛΜΗΟΠΡΣΤΥΦΧΙΑΒΕΗΙΚΜΝΟΡΤΧΥΖ",
)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")  # Cyrillic script presence
# Russian-Ruble currency cues and the Russian VAT marker НДС. Bare Latin "RUB"
# is excluded (homograph of a spice "rub"); it only counts next to an amount.
_RUB_CUES = ("₽", "РУБ", "НДС")
_RUB_AMOUNT_RE = re.compile(r"\d[\d.,]*\s*(?:₽|РУБ|Р\.|\bRUB\b)")
# Accent folding for uppercase Latin/Turkish/German diacritics (blob is
# uppercased before translation, so only uppercase forms are mapped).
_ACCENTS = str.maketrans(
    "ÄÖÜẞŞĞİÇÉÈÀÂÊÔÛŪĄČĘĖĮŠŲŽŁŚŹŻÓŃĆ",
    "AOUSSGICEEAAEOUUACEEISUZLSZZONC",
)


def _strip_marks(text: str) -> str:
    """Remove combining marks (Greek tonos: ``ΣΎΝΟΛΟ`` -> ``ΣΥΝΟΛΟ``)."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _haystack(extracted: dict[str, Any]) -> str:
    """Build an uppercase, accent-folded search blob from the extraction."""
    parts = [
        str(extracted.get("vendor") or ""),
        str(extracted.get("vendor_address") or ""),
        str(extracted.get("vendor_legal_name") or ""),
        str(extracted.get("vendor_vat") or ""),
        str(extracted.get("raw_text") or ""),
    ]
    blob = " ".join(parts).upper()
    return blob.translate(_ACCENTS)


def _contains_word(blob: str, token: str) -> bool:
    """Substring match with word boundaries (tokens may contain spaces/dots)."""
    return (
        re.search(r"(?<![A-Z0-9])" + re.escape(token) + r"(?![A-Z0-9])", blob)
        is not None
    )


def _any_token(blob: str, tokens: tuple[str, ...]) -> bool:
    return any(_contains_word(blob, t) for t in tokens)


def _canadian_phone(blob: str) -> bool:
    """True when a North American phone number has a Canadian area code."""
    return any(
        (m.group(1) or m.group(2)) in _CA_AREA_CODES
        for m in _US_PHONE_RE.finditer(blob)
    )


def _zip_fits_state(found: str) -> bool:
    """False when a state code with a known ZIP range has a ZIP outside it."""
    tail = _STATE_ZIP_TAIL_RE.search(found)
    if tail is None:
        return True
    ranges = _ZIP3_RANGES.get(tail.group(1))
    prefix = int(tail.group(2))
    return ranges is None or any(lo <= prefix <= hi for lo, hi in ranges)


def _is_us_address(blob: str) -> bool:
    """A printed "City, ST 12345" (or "City, Illinois 62701") address.

    A Canadian province and postal code on the same document outranks it; a US
    ZIP is digits only, so the two do not overlap on one address.
    """
    if _CA_POSTAL_RE.search(blob):
        return False
    if not (
        any(_zip_fits_state(m.group()) for m in _US_STATE_ZIP_RE.finditer(blob))
        or _US_STATE_NAME_ZIP_RE.search(blob) is not None
    ):
        return False
    # A document in another currency with no dollar price is a European one
    # whose postcode happens to follow a state-like code ("Berlin, DE 10115").
    printed = _printed_currency(blob)
    return printed in (None, "USD") or _DOLLAR_PRICE_RE.search(blob) is not None


# Evidence that a "$" is not a US dollar: another dollar code or symbol, the
# GST/QST of Australia, New Zealand and Canada (a US receipt has sales tax
# only), an Australian "NSW 2000" state and four-digit postcode, a phone
# with a trunk prefix in parentheses.
_OTHER_DOLLAR_RE = re.compile(
    r"(?<![A-Z0-9])(?:NZD|AUD|CAD|HKD|SGD|MXN|QST)(?![A-Z0-9])"
    # bare "GST" is "guests" on a restaurant check ("GST 2"): only a tax line
    r"|(?<![A-Z0-9])GST\s*(?:[:#]?\s*(?:\d+[.,]\d|\$|\d+\s*%)|INCL|INCLUDED|REG|NO\b)"
    r"|(?<![A-Z0-9])(?:NZ|AU|CA|HK|A|C|S)\$"
    r"|(?<![A-Z0-9])(?:NSW|VIC|QLD|TAS|ACT|NT|SA|WA)\s+\d{4}(?!\d)"
    r"|\(0\d{1,4}\)\s?\d"  # a trunk-prefix phone: "(0207) 555-1234", "(02) 9555 1234"
)


def _other_currency_cue(blob: str) -> bool:
    """Another currency, or another country's dollar, is printed on the document."""
    return _OTHER_DOLLAR_RE.search(blob) is not None or any(
        _currency_has_evidence(blob, code)
        for code in ("EUR", "GBP", "RUB", "TRY", "KZT", "PLN", "GEL")
    )


def _is_us_by_format(blob: str) -> bool:
    """US from the way the document is written, when no address names a state.

    Needs two of: a ``(xxx) xxx-xxxx`` phone with a non-Canadian area code, a
    printed ``$`` price, a ``City, ST`` line end, a US-only wording (sales tax,
    gratuity, tip, balance due, cashier); and at least one of the phone or the
    ``$``. Weaker than an address, so it is checked after every other place.
    """
    if _canadian_phone(blob) or _other_currency_cue(blob):
        return False
    phone = _US_PHONE_RE.search(blob) is not None
    dollar = _DOLLAR_PRICE_RE.search(blob) is not None
    city_state = _US_CITY_STATE_END_RE.search(blob) is not None
    wording = _US_TEXT_CUES_RE.search(blob) is not None
    return (phone or dollar) and (phone + dollar + city_state + wording) >= 2


def is_us_text(text: str) -> bool:
    """True when ``text`` reads as a US document (the parser's date-order switch)."""
    return infer_jurisdiction_with_basis({"raw_text": text})[0] == "US"


def is_north_american_text(text: str) -> bool:
    """True when ``text`` reads as a US or Canadian document (dollar receipts
    with sales taxes added on top of the subtotal)."""
    code = infer_jurisdiction_with_basis({"raw_text": text})[0]
    # A bare TPS line can make a French receipt "CA": a Canadian receipt for
    # this reader prints no euro, pound or French TVA.
    return code == "US" or (code == "CA" and not _NOT_DOLLAR.search(text))


_NOT_DOLLAR = re.compile(r"€|£|\bEUR\b|\bGBP\b|\bTVA\b", re.IGNORECASE)


_DOLLARS = frozenset({"USD", "CAD", "AUD", "NZD", "SGD", "HKD"})


def document_currency(raw: dict[str, Any], default: str = "EUR") -> str:
    """The ISO currency of an extraction: a bare "$" is the dollar of the
    document's country (CAD on a Canadian slip), not always USD."""
    from alibi.normalizers.currency import normalize_currency

    printed = str(raw.get("currency") or "").strip()
    own = JURISDICTION_CURRENCY.get(str(raw.get("country") or ""))
    if printed == "$" and own in _DOLLARS:
        return own
    return normalize_currency(printed or default)


def infer_jurisdiction(
    extracted: dict[str, Any], default_country: str | None = None
) -> str | None:
    """Infer the jurisdiction code (see :func:`infer_jurisdiction_with_basis`)."""
    return infer_jurisdiction_with_basis(extracted, default_country)[0]


# How a country was decided, strongest first. "trip" (dates of neighbouring
# facts) and "manual" (an owner correction in the YAML) are set outside this
# module; weaker bases never overwrite them on re-processing.
STRONG_BASES = frozenset({"fiscal_qr", "document", "manual", "trip"})
WEAK_BASES = frozenset({"script", "folder"})
# Bases that, once stored in a .alibi.yaml, are never re-derived (see
# apply_jurisdiction): the YAML is the human-editable source of truth.
YAML_FINAL_BASES = frozenset({"fiscal_qr", "document", "manual"})


def infer_jurisdiction_with_basis(
    extracted: dict[str, Any], default_country: str | None = None
) -> tuple[str | None, str | None]:
    """Infer the jurisdiction code from address / tax terms / currency cues.

    Returns ``(code, basis)`` where basis is ``fiscal_qr`` (decoded QR),
    ``document`` (a place / tax-id / currency printed on the document),
    ``script`` (only the writing system), ``folder`` (script tie broken by the
    inbox folder default), or ``(None, None)`` when nothing was found.
    Order matters — more specific signals win first.

    ``default_country`` (the inbox folder default) is consulted only by the
    script-only Cyrillic fallback: Cyrillic text alone says "a Cyrillic-script
    country", and the folder is the better tie-breaker between Russia and e.g.
    Kazakhstan than a hard-coded RU.
    """
    # 0. A decoded fiscal QR code (RU ФНС / KZ ОФД / AT RKSV) names its
    #    country unambiguously -- stronger than any text heuristic.
    qr = extracted.get("fiscal_qr")
    if isinstance(qr, dict) and qr.get("country"):
        return str(qr["country"]), "fiscal_qr"

    blob = _haystack(extracted)
    # Greek-script Cyprus tokens are checked against the un-folded raw text.
    raw_upper = (
        str(extracted.get("vendor_address") or "")
        + " "
        + str(extracted.get("raw_text") or "")
    ).upper()

    # 0b. A printed US address ("Springfield, IL 62701"): the state and ZIP name
    #     the country before any place-name token below can (US towns share
    #     names with Canadian, Cypriot and Turkish ones: Waterloo IA, Girne
    #     Kebab in Houston).
    if _is_us_address(blob):
        return "US", "document"

    # 1. Northern Cyprus — most specific (shares Turkish Lira with Turkey).
    if _any_token(blob, _NORTH_CYPRUS_TOKENS):
        return "CY-NORTH", "document"

    # 2. Canada — provinces/cities or HST-PST-QST(-TPS/TVQ) tax terms are strong.
    #    Bare "CANADA" only counts when it is not part of a drink/brand phrase.
    #    "PST" after a clock time is a US time zone, not the provincial tax.
    canada_strong = (
        _any_token(blob, _CANADA_PLACES)
        or _any_token(_TIME_ZONE_RE.sub(" ", blob), _CANADA_TAX)
        or _CANADA_GST_RE.search(blob) is not None
        or _CA_POSTAL_RE.search(blob) is not None
    )
    canada_bare = _contains_word(blob, "CANADA") and not any(
        b in blob for b in _CANADA_BRAND_NOISE
    )
    if canada_strong or canada_bare:
        return "CA", "document"

    # 3. Austria — places or the ATU VAT prefix.
    if _any_token(blob, _AUSTRIA_TOKENS) or _ATU_VAT_RE.search(blob):
        return "AT", "document"

    # 3b. Lithuania / Poland / Germany / Georgia -- places or national VAT ids.
    if (
        _any_token(blob, _LITHUANIA_TOKENS)
        or _LT_VAT_RE.search(blob)
        or _LT_PVM_RE.search(blob)
    ):
        return "LT", "document"
    # A lone "NIP" yields to a printed Cyprus place (a Nicosia fish wholesaler
    # lists a product code "NIP"); PTU, PLN, zł or PARAGON FISKALNY do not. The
    # words POLSKA / POLAND yield to any Cyprus cue (a product "Sour Cream
    # Polska" on a Limassol receipt); a Polish city name does not.
    pl_cues = {m.group(0).strip() for m in _PL_CUES_RE.finditer(blob)}
    cyprus_place = _has_cyprus_place(blob, raw_upper)
    if (
        _any_token(blob, _POLAND_CITY_TOKENS)
        or (
            _any_token(blob, _POLAND_NAME_TOKENS)
            and not (cyprus_place or _has_fpa(blob, raw_upper))
        )
        or (pl_cues and (pl_cues != {"NIP"} or not cyprus_place))
    ):
        return "PL", "document"
    if _any_token(blob, _GERMANY_TOKENS) or _DE_VAT_RE.search(blob):
        return "DE", "document"
    if _IT_CUES_RE.search(blob):
        return "IT", "document"
    if (
        _any_token(blob, _GEORGIA_TOKENS)
        or _has_gel_cue(blob)
        or len(_GEORGIAN_RE.findall(blob)) >= 5
    ):
        return "GE", "document"

    # 4. Turkey mainland.
    if _any_token(blob, _TURKEY_TOKENS):
        return "TR", "document"

    # 4a. Kazakhstan — checked before Russia because Russian-language KZ
    #     receipts carry the same НДС / ИНН / Cyrillic cues.
    if _is_kazakhstan(blob, raw_upper):
        return "KZ", "document"

    # 4b. Russia — STRONG signals: a Cyrillic/Latin Russian place name or a
    #     ₽/РУБ/НДС currency-or-VAT cue. These pin the country regardless of the
    #     printed currency (a Russian vendor may still invoice in EUR).
    if (
        _any_token(blob, _RUSSIA_TOKENS)
        or any(t in raw_upper for t in _RUSSIA_TOKENS_CYRILLIC)
        or _has_rub_cue(blob)
    ):
        return "RU", "document"
    # 4c. Greece, before the Cyprus rules: ΦΠΑ and Greek script are shared.
    if _is_greece(extracted, blob, raw_upper):
        return "GR", "document"
    # 4d. An Italian city as the vendor's own place: weaker than every place or
    #    tax cue above and than any Cyprus cue or foreign VAT id below it.
    if _is_italy_place(extracted, blob, raw_upper):
        return "IT", "document"
    # 5. Republic of Cyprus: place names (Latin or Greek), or the Greek VAT
    #    marker ΦΠΑ that appears on essentially every Cyprus receipt.
    #    In the text folded to Greek only a standalone ΦΠΑ counts: folded
    #    Cyrillic words can spell Greek place names ("ПАФОС", pathos).
    if _has_cyprus_place(blob, raw_upper) or _has_fpa(blob, raw_upper):
        return "CY", "document"

    # 5a. The vendor's own EU VAT number, when it passes its format check
    #     (prefix and length, and the Cypriot check letter): a receipt that
    #     names no place still says where the seller is registered.
    vat = str(extracted.get("vendor_vat") or extracted.get("issuer_vat") or "")
    vat_country = eu_vat_country(vat)
    if vat_country in JURISDICTION_CURRENCY and _has_country_prefix(vat):
        return vat_country, "document"

    # 5b. Cyrillic *script* alone is a LANGUAGE signal, not a country: Russian is
    #     spoken across many EUR/other-currency countries. It is checked only
    #     after every place/tax signal (a Limassol shop printing "Банковские
    #     карты" is Cyprus). Treat heavy Cyrillic as Russia ONLY when no
    #     different currency is explicitly printed -- otherwise a Russian-
    #     speaking cafe that prices in EUR ("Основной зал" + "3.00 eur") would
    #     be mislabelled RU/RUB -- and defer to a Cyrillic-script folder
    #     default (KZ/BY/...) when one is given.
    #     Greek letters outnumbering the Cyrillic ones are a Greek receipt
    #     with a few look-alikes misread ("ВАΣІΛΕΩΣ ΚΩΝΣТАNTINOY").
    cyrillic = len(_CYRILLIC_RE.findall(raw_upper))
    if len(_CYRILLIC_RE.findall(blob)) >= 5 and not (
        len(_GREEK_RE.findall(raw_upper)) > cyrillic
    ):
        printed = _printed_currency(blob)
        if printed is None or printed == "RUB":
            folder = (default_country or "").strip().upper()
            if folder in _CYRILLIC_SCRIPT_COUNTRIES and printed != "RUB":
                return folder, "folder"
            return "RU", "script"

    # 6. Currency-only fallback when no place is recognised.
    if _has_try_cue(blob):
        return "TR", "document"
    if _contains_word(blob, "CAD") or _contains_word(blob, "C$"):
        return "CA", "document"

    # 6a. A US-formatted document with no address to name a state: phone,
    #     dollar prices and US wording together.
    if _is_us_by_format(blob):
        return "US", "document"

    # 6b. A bare number of the Cypriot VAT shape with a valid check letter
    #     (1 in 26 by chance), only once no currency or script cue spoke.
    if vat_country == "CY":
        return "CY", "document"

    # 7. Greek-script fallback: substantial Greek text with no other signal is
    #    taken as a Republic-of-Cyprus receipt (weak: trip context may move it
    #    to Greece). Greece proper is decided by step 4c, from its own cues.
    #    N.Cyprus/Turkey/Canada are caught above.
    if len(_GREEK_RE.findall(blob)) >= 5:
        return "CY", "script"

    return None, None


def _has_fpa(blob: str, raw_upper: str) -> bool:
    """The Greek VAT marker ΦΠΑ, also as Cyrillic/Latin look-alikes of it."""
    return bool(
        _FPA_RE.search(blob)
        or _FPA_RE.search(raw_upper)
        or _FOLDED_FPA_RE.search(raw_upper.translate(_TO_GREEK))
    )


def _has_cyprus_place(blob: str, raw_upper: str) -> bool:
    """A Cyprus place name (Latin, Greek script, or an ambiguous name + postcode)."""
    return (
        _any_token(blob, _CYPRUS_TOKENS)
        or any(t in raw_upper for t in _CYPRUS_TOKENS_GREEK)
        or _CYPRUS_AMBIGUOUS_RE.search(blob) is not None
    )


def _is_italy_place(extracted: dict[str, Any], blob: str, raw_upper: str) -> bool:
    """An Italian city or country name ends the vendor's address.

    A restaurant name in the address field ("Napoli Pizza, Makarios Ave 12",
    "Little Italy, Griva Digeni 5") is not a place: only the last comma-
    separated part of the address counts. A Cyprus place, the Greek VAT marker
    ΦΠΑ, or a vendor VAT number of another country vetoes the rule.
    """
    if _has_cyprus_place(blob, raw_upper) or _has_fpa(blob, raw_upper):
        return False
    vat = str(extracted.get("vendor_vat") or extracted.get("issuer_vat") or "")
    if eu_vat_country(vat) not in (None, "IT"):
        return False
    address = str(extracted.get("vendor_address") or "")
    last = _vendor_zone({"a": address.rsplit(",", 1)[-1]}, ("a",))
    return _any_token(last, _ITALY_PLACES)


def _vendor_zone(extracted: dict[str, Any], keys: tuple[str, ...]) -> str:
    """Uppercase text of the given fields, Latin accents folded, Greek tonos removed."""
    text = " ".join(str(extracted.get(k) or "") for k in keys).upper()
    return _strip_marks(text).translate(_ACCENTS)


def _word_in(text: str, tokens: tuple[str, ...]) -> bool:
    """Token match with Unicode word boundaries (Greek and Latin alike)."""
    return any(
        re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", text) is not None
        for t in tokens
    )


def _is_greece(extracted: dict[str, Any], blob: str, raw_upper: str) -> bool:
    """Greek cues, none of which Cyprus receipts print.

    Strong: an EL/GR VAT number or an ΑΦΜ label with a nine-digit number, both
    passing the AFM check digit. Weaker: a Greek city plus a five-digit postcode
    (or the country name) in the vendor's address, or the Greek 24% rate (or
    13% with 6%) on a ΦΠΑ line; a Cyprus rate on a ΦΠΑ line vetoes that cue. A
    Cyprus place in the vendor fields vetoes every cue; the weaker cues are also
    vetoed by a Cyprus place anywhere. A Cyprus word in an item line
    ("HALLOUMI CYPRUS") does not outvote a valid AFM.
    """
    vendor_fields = _vendor_zone(
        extracted, ("vendor", "vendor_address", "vendor_legal_name")
    )
    if _has_cyprus_place(vendor_fields, vendor_fields):
        return False
    vat = str(extracted.get("vendor_vat") or extracted.get("issuer_vat") or "")
    if eu_vat_country(vat) == "GR" and _has_country_prefix(vat):
        return True
    if any(afm_valid(m.group(1)) for m in _AFM_LABEL_RE.finditer(blob)):
        return True
    if _has_cyprus_place(blob, raw_upper):
        return False
    address = _vendor_zone(extracted, ("vendor_address",))
    if _word_in(address, _GREECE_COUNTRY_NAMES):
        return True
    if _word_in(address, _GREECE_PLACES) and _GREEK_POSTCODE_RE.search(address):
        return True
    vat_lines = _vat_lines(blob)
    if _CY_RATE_RE.search(vat_lines):
        return False
    rates = {m.group(1) for m in _GR_RATE_RE.finditer(vat_lines)}
    return "24" in rates or {"13", "6"} <= rates


def _vat_lines(blob: str) -> str:
    """The lines that state VAT: those naming ΦΠΑ, and the line after a bare one.

    A rate elsewhere ("ΕΚΠΤΩΣΗ 24,00%", a discount) is not a VAT rate.
    """
    kept: list[str] = []
    header = False
    for line in blob.split("\n"):
        if header or _has_fpa(line, line):
            kept.append(line)
        header = _has_fpa(line, line) and "%" not in line
    return "\n".join(kept)


def _has_country_prefix(vat: str) -> bool:
    """True when the VAT number starts with a two-letter country code."""
    v = vat.strip().upper().replace(" ", "")
    return len(v) > 2 and v[:2].isalpha()


# Countries whose receipts are commonly printed in Cyrillic; used only to let a
# folder default break the script-only tie (see infer_jurisdiction step 5b).
_CYRILLIC_SCRIPT_COUNTRIES = frozenset({"RU", "KZ", "BY", "KG", "UZ", "TJ", "UA"})


def _has_kzt_cue(blob: str) -> bool:
    return any(c in blob for c in _KZT_CUES) or _TG_AMOUNT_RE.search(blob) is not None


def _is_kazakhstan(blob: str, raw_upper: str) -> bool:
    """True when the text carries Kazakhstan-only signals.

    A tenge cue is decisive. The weaker KZ-only markers (БИН/ИИН, КГД, a .kz
    domain, Kazakh-specific letters, a KZ place name) count only when no
    Russia-only cue (₽/РУБ, ФНС, ККТ, nalog.gov.ru) is present.
    """
    if _has_kzt_cue(blob):
        return True
    kazakh_letters = len(_KAZAKH_LETTERS.intersection(raw_upper)) >= 2
    weak = (
        _KZ_ID_RE.search(blob) is not None
        or _KZ_DOMAIN_RE.search(blob) is not None
        or kazakh_letters
        or _any_token(blob, _KAZAKHSTAN_TOKENS)
        or any(
            re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", raw_upper)
            for t in _KAZAKHSTAN_TOKENS_CYRILLIC
        )
    )
    if not weak:
        return False
    russia_only = (
        "₽" in blob
        or _RUB_AMOUNT_RE.search(blob) is not None
        or _contains_word(blob, "РУБ")
        or _RU_ONLY_RE.search(blob) is not None
    )
    return not russia_only


def _has_try_cue(blob: str) -> bool:
    return (
        "₺" in blob
        or _any_token(blob, _TRY_CUES)
        or _TL_AMOUNT_RE.search(blob) is not None
    )


def _has_rub_cue(blob: str) -> bool:
    return (
        "₽" in blob
        or _any_token(blob, _RUB_CUES)
        or _RUB_AMOUNT_RE.search(blob) is not None
    )


def _has_gel_cue(blob: str) -> bool:
    # "GEL" only as a word: names such as AGGELA or ANGELIKI contain it.
    return any(c in blob for c in _GEL_CUES) or _contains_word(blob, "GEL")


# A line that states an amount owed; a lone currency symbol on such a line is a
# real price. On another line it counts only as the end of a price (see
# _symbol_evidence); inside an item name it may be an OCR misread.
_TOTAL_WORDS = (
    "TOTAL",
    "SUBTOTAL",
    "AMOUNT",
    "BALANCE",
    "ΣΥΝΟΛΟ",
    "ΠΛΗΡΩΤΕΟ",
    "ΠΟΣΟ",
    "ИТОГ",
    "СУММА",
)


def _symbol_evidence(blob: str, symbol: str) -> bool:
    """A currency symbol printed twice or more, once on a total line, or as the
    symbol of the price that ends a line.

    One stray symbol inside an item description (``Fresh Milk, -£0.80, 2 L 1
    2.67``) is not a printed currency; ``Latte 3.50 €`` is.
    """
    if blob.count(symbol) >= 2:
        return True
    sym = re.escape(symbol)
    price_end = re.compile(rf"(?:{sym}\s?\d[\d\s.,]*|\d[\d\s.,]*\s?{sym})\s*$")
    return any(
        symbol in line
        and (
            _any_token(_strip_marks(line), _TOTAL_WORDS)
            or price_end.search(line) is not None
        )
        for line in blob.split("\n")
    )


def _currency_has_evidence(blob: str, code: str) -> bool:
    """True if ISO ``code`` has an explicit symbol/code/cue printed in ``blob``."""
    if code == "EUR":
        return _symbol_evidence(blob, "€") or _contains_word(blob, "EUR")
    if code == "GBP":
        return _symbol_evidence(blob, "£") or _contains_word(blob, "GBP")
    if code == "USD":
        return _contains_word(blob, "USD")
    if code == "RUB":
        return _has_rub_cue(blob)
    if code in ("TRY", "TL"):
        return _has_try_cue(blob)
    if code == "KZT":
        return _has_kzt_cue(blob)
    if code == "PLN":
        return _contains_word(blob, "PLN") or _PL_CUES_RE.search(blob) is not None
    if code == "GEL":
        return _has_gel_cue(blob)
    return False


def _printed_currency(blob: str) -> str | None:
    """Return the single currency explicitly printed in the text, or None.

    Detects only unambiguous symbols/codes -- the bare ``$`` is excluded because
    USD/CAD/AUD ambiguity is the jurisdiction layer's job, not this guard's.
    Returns None when zero or more than one distinct currency is printed (a real
    multi-currency receipt is left to the jurisdiction-canonical logic).
    """
    found = set()
    for code in ("EUR", "GBP", "USD", "RUB", "TRY", "KZT", "PLN", "GEL"):
        if _currency_has_evidence(blob, code):
            found.add(code)
    return found.pop() if len(found) == 1 else None


def foreign_printed_currency(extracted: dict[str, Any], country: str) -> str | None:
    """The currency printed on the document when it is not ``country``'s.

    Returns the single printed currency when it differs from the country's
    canonical one and the text shows no cue for the canonical one; else None.
    """
    canonical = JURISDICTION_CURRENCY.get(country)
    if not canonical:
        return None
    blob = _haystack(extracted)
    printed = _printed_currency(blob)
    if printed and printed != canonical and not _currency_has_evidence(blob, canonical):
        return printed
    # A dollar price is not a printed currency by itself (USD, CAD, AUD share
    # the symbol), but it is evidence against a country that does not use the
    # dollar: a US slip near a Cyprus trip stays out of that trip.
    if (
        printed is None
        and canonical not in ("USD", "CAD")
        and _DOLLAR_PRICE_RE.search(blob)
        and not _currency_has_evidence(blob, canonical)
    ):
        return "USD"
    return None


def resolve_currency(extracted: dict[str, Any], jurisdiction: str | None) -> str | None:
    """Resolve the canonical currency given the inferred jurisdiction.

    Handles the two real failure modes:
      * ambiguous ``$`` -> USD when the jurisdiction is Canada (CAD),
      * multi-currency Northern-Cyprus receipts (TRY + EUR + USD) where the
        canonical/total currency is always the Turkish Lira.
    Returns an ISO 4217 code, or None to leave the existing value untouched.
    """
    # Lazy import to avoid a cycle (currency imports nothing heavy, but keep tidy).
    from alibi.normalizers.currency import normalize_currency

    blob = _haystack(extracted)
    current_raw = str(extracted.get("currency") or "").strip()
    current = normalize_currency(current_raw) if current_raw else ""

    # 1. A known jurisdiction's currency is canonical for a receipt issued
    #    there: it is the currency of the printed total. This overrides the
    #    extracted value -- fixing the symbol-derived USD->CAD bug and
    #    self-healing any earlier mis-tagging. Turkish jurisdictions -> TRY.
    if jurisdiction in ("TR", "CY-NORTH"):
        return "TRY"
    if jurisdiction and jurisdiction in JURISDICTION_CURRENCY:
        canonical = JURISDICTION_CURRENCY[jurisdiction]
        # Printed-currency guard: a jurisdiction inferred from language/script
        # alone (e.g. a Cyrillic room name "Основной зал" -> RU) must not
        # override an explicitly printed currency. When the receipt prints a
        # single, different currency and shows NO cue for the canonical one
        # (no ₽/РУБ/НДС for RUB, etc.), the printed currency is authoritative.
        # A genuine multi-currency receipt prints >1 currency -> printed is None
        # -> canonical wins, preserving the Northern-Cyprus/Canada behaviour.
        printed = _printed_currency(blob)
        if (
            printed
            and printed != canonical
            and not _currency_has_evidence(blob, canonical)
        ):
            logger.info(
                "Currency guard: printed %s overrides %s-canonical %s",
                printed,
                jurisdiction,
                canonical,
            )
            return printed
        return canonical

    # 2. Unknown jurisdiction: trust an explicitly printed currency first (a word
    #    like "EUR"/"USD" or a symbol), then fall back to unambiguous symbol cues,
    #    rather than trusting a possibly-stale currency field.
    printed = _printed_currency(blob)
    if printed:
        return printed
    if _has_try_cue(blob):
        return "TRY"
    if _has_kzt_cue(blob):
        return "KZT"
    if _has_rub_cue(blob):
        return "RUB"
    if "€" in blob:
        return "EUR"
    if "£" in blob:
        return "GBP"
    return current or None


def apply_jurisdiction(
    extracted: dict[str, Any], default_country: str | None = None
) -> None:
    """Mutate ``extracted`` in place: set ``country`` and canonical ``currency``.

    ``default_country`` (e.g. the inbox folder default) is used only as a weak
    fallback for the country field; it never overrides an extracted currency.
    """
    if not extracted:
        return

    # A country already recorded in the document's YAML on strong evidence (or
    # by the owner) is final: re-reading raw_text must not overturn it. Only
    # a currency the YAML leaves empty is derived, from that country.
    prior_basis = extracted.get("country_basis")
    if prior_basis in YAML_FINAL_BASES and extracted.get("country"):
        if not str(extracted.get("currency") or "").strip():
            # The country's own currency, without the printed-currency guard:
            # that guard is for countries guessed from script alone.
            country = str(extracted["country"])
            filled = (
                "TRY"
                if country in ("TR", "CY-NORTH")
                else JURISDICTION_CURRENCY.get(country)
            ) or resolve_currency(extracted, None)
            if filled:
                extracted["currency"] = filled
        return

    jurisdiction, basis = infer_jurisdiction_with_basis(
        extracted, default_country=default_country
    )
    # A previous trip-context or manual decision outranks a script/folder
    # guess (or no signal) on re-processing; a document/QR signal still wins.
    if (
        prior_basis == "trip"
        and extracted.get("country")
        and basis not in ("fiscal_qr", "document")
    ):
        jurisdiction, basis = str(extracted["country"]), prior_basis
    inferred = jurisdiction is not None
    if jurisdiction is None and default_country:
        jurisdiction = default_country.strip().upper() or None
        basis = "folder" if jurisdiction else None

    if jurisdiction:
        extracted["country"] = jurisdiction
    if basis:
        extracted["country_basis"] = basis

    # Resolve currency authoritatively. Pass the jurisdiction only when it was
    # actually inferred -- a folder-default guess must not force its currency;
    # resolve_currency then falls back to text symbols/cues, leaving a genuinely
    # signal-less doc's currency untouched.
    resolved = resolve_currency(extracted, jurisdiction if inferred else None)
    if resolved:
        extracted["currency"] = resolved
