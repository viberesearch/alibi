"""Fuzzy vendor-identity clustering (OCR-variant VATs, cross-script names).

Exact VAT/name matching spawns a separate identity per OCR variant, which then
makes cloud formation veto the merge (two distinct identity_ids => same-merchant
veto). These tests lock in the fuzzy fallback that unifies the real-world
clusters the 2026-06 manual vendor-key reconciliation had to fix by hand, while
NOT merging genuinely different merchants.
"""

from __future__ import annotations

import os
import tempfile

import pytest

os.environ["ALIBI_TESTING"] = "1"

from alibi.config import Config, reset_config
from alibi.db.connection import DatabaseManager
from alibi.identities import matching, store


@pytest.fixture
def db():
    reset_config()
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    config = Config(db_path=db_path)
    manager = DatabaseManager(config)
    if not manager.is_initialized():
        manager.initialize()
    yield manager
    manager.close()
    os.unlink(db_path)


def _seed(db, name: str, *, vat: str | None = None, slug: str | None = None) -> str:
    """Create a vendor identity with name/normalized_name/vat members."""
    from alibi.normalizers.vendors import normalize_vendor_slug

    identity_id = store.create_identity(db, "vendor", name)
    store.add_member(db, identity_id, "name", name)
    store.add_member(
        db, identity_id, "normalized_name", slug or normalize_vendor_slug(name)
    )
    if vat:
        store.add_member(db, identity_id, "vat_number", vat)
        store.add_member(db, identity_id, "vendor_key", vat.upper().replace(" ", ""))
    return identity_id


class TestOcrVariantVat:
    """Same name, OCR-variant VAT -> same identity."""

    def test_papas_ocr_variant_vat(self, db):
        # PAPAS: 10355430K vs 103055400K (ratio ~0.84) with identical name.
        seeded = _seed(db, "PAPAS HYPERMARKET", vat="103055400K")
        found = matching.find_vendor_identity(
            db, vendor_name="PAPAS HYPERMARKET", registration="10355430K"
        )
        assert found is not None
        assert found["id"] == seeded

    def test_lidl_ocr_digit_for_letter(self, db):
        # LIDL: 30010823A vs 300108234 (A<->4 OCR confusion), name identical.
        seeded = _seed(db, "LIDL", vat="30010823A")
        found = matching.find_vendor_identity(
            db, vendor_name="LIDL", registration="300108234"
        )
        assert found is not None
        assert found["id"] == seeded

    def test_country_prefixed_variant(self, db):
        # S & A: CY10431313S vs CY1043131S (extra digit).
        seeded = _seed(db, "S & A Hospitality Ltd", vat="CY10431313S")
        found = matching.find_vendor_identity(
            db, vendor_name="S & A Hospitality Ltd", registration="CY1043131S"
        )
        assert found is not None
        assert found["id"] == seeded


class TestCrossScriptName:
    """Greek/Latin name variants, VAT missing or garbled -> same identity."""

    def test_greek_latin_name_no_vat(self, db):
        # Latin "SKLAVENITIS COLUMBIA" seeded; a Greek-script scan arrives with
        # no VAT. normalize_vendor_slug transliterates, but OCR garble can leave
        # the slugs merely *similar* -- the fuzzy name rule must still unify.
        seeded = _seed(db, "SKLAVENITIS COLUMBIA", vat="10033253D")
        found = matching.find_vendor_identity(
            db, vendor_name="SKLAVENITISS COLUMBIA"  # one OCR'd extra letter
        )
        assert found is not None
        assert found["id"] == seeded

    def test_garbled_name_with_variant_vat(self, db):
        seeded = _seed(db, "YPERAGORA HADJIANTONIS", vat="60024172V")
        found = matching.find_vendor_identity(
            db, vendor_name="YPERAGORA HADJIANTONIS", registration="60024172"
        )
        assert found is not None
        assert found["id"] == seeded


class TestNoFalseMerges:
    """Different merchants must NOT be clustered together."""

    def test_different_name_similar_vat_not_merged(self, db):
        # Near-sequential VATs but clearly different names -> no merge.
        _seed(db, "ACME GROCERIES", vat="10000001A")
        found = matching.find_vendor_identity(
            db, vendor_name="ZENITH HARDWARE", registration="10000002A"
        )
        assert found is None

    def test_different_vat_same_short_generic_handled_by_exact_only(self, db):
        # Two different shops, different VATs, unrelated names: no fuzzy merge.
        _seed(db, "Blue Market", vat="11111111A")
        found = matching.find_vendor_identity(
            db, vendor_name="Red Bazaar", registration="22222222B"
        )
        assert found is None

    def test_name_only_contradicting_vat_blocked(self, db):
        # Same name family but VATs that clearly contradict (e.g. a chain vs an
        # unrelated shop that happens to share a word) should not merge on name
        # alone when both carry strongly-different VATs.
        _seed(db, "Central Market", vat="50000000A")
        found = matching.find_vendor_identity(
            db, vendor_name="Central Market", registration="99999999Z"
        )
        # The exact-name pass also skips an identity whose VATs all differ.
        assert found is None


class TestEndToEndEnsureAndFormation:
    """The payoff: two OCR-variant scans resolve to one identity, which removes
    the cloud-formation veto that previously split the merchant."""

    def test_ensure_unifies_ocr_variant_and_collects_member(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        first = ensure_vendor_identity(
            db, vendor_name="PAPAS HYPERMARKET", vat_number="103055400K"
        )
        second = ensure_vendor_identity(
            db, vendor_name="PAPAS HYPERMARKET", vat_number="10355430K"
        )
        assert first is not None
        assert first == second  # same identity, not a new one

        # Both VAT variants are now recorded on the one identity.
        vats = {m["value"] for m in store.get_members_by_type(db, first, "vat_number")}
        assert vats == {"103055400K", "10355430K"}

    def test_formation_no_longer_vetoes_unified_identity(self, db):
        from alibi.clouds.formation import BundleSummary, BundleType, _vendor_score
        from alibi.identities.matching import ensure_vendor_identity
        from decimal import Decimal

        # Both scans resolve to the same identity via ensure_vendor_identity.
        idA = ensure_vendor_identity(db, vendor_name="LIDL", vat_number="30010823A")
        idB = ensure_vendor_identity(db, vendor_name="LIDL", vat_number="300108234")
        assert idA == idB

        a = BundleSummary(
            bundle_id="a",
            bundle_type=BundleType.BASKET,
            vendor="LIDL",
            vendor_key="30010823A",
            identity_id=idA,
        )
        b = BundleSummary(
            bundle_id="b",
            bundle_type=BundleType.PAYMENT_RECORD,
            vendor="LIDL",
            vendor_key="300108234",
            identity_id=idB,
        )
        # Same identity_id -> full vendor score (was a 0.0 veto when the two OCR
        # variants produced distinct identities).
        assert _vendor_score(a, b) == Decimal("1")


class TestExactPathsUnchanged:
    """The fuzzy fallback only fires after the exact passes; verify those still
    short-circuit so behavior for clean data is unchanged."""

    def test_exact_vat_match(self, db):
        seeded = _seed(db, "ALPHAMEGA", vat="10027397Z")
        found = matching.find_vendor_identity(db, registration="10027397Z")
        assert found is not None and found["id"] == seeded

    def test_no_signal_returns_none(self, db):
        _seed(db, "Some Shop", vat="10000000A")
        assert matching.find_vendor_identity(db) is None

    def test_unknown_vendor_returns_none(self, db):
        _seed(db, "Known Shop", vat="10000000A")
        assert (
            matching.find_vendor_identity(db, vendor_name="Totally Unrelated Emporium")
            is None
        )


class TestLegalNameAndSoleTrader:
    """One merchant printed under a brand on one document and a legal entity or
    a person on another resolves to one identity, unless tax ids differ."""

    def test_goods_receipt_without_tax_id_gets_name_only_identity(self, db):
        """Names are evidence for clustering; the tax id is identity."""
        from alibi.identities.matching import ensure_vendor_identity

        goods = ensure_vendor_identity(
            db, vendor_name="Вареничная Альфа", legal_name="ИП Тестовые Пельмени"
        )
        fiscal = ensure_vendor_identity(
            db,
            vendor_name="Тестовые Пельмени",
            legal_name="ИП Тестовые Пельмени",
            tax_id="123456789012",
        )
        assert goods is not None and fiscal is not None
        assert goods != fiscal
        assert _values(db, goods, "tax_id") == []
        assert _values(db, fiscal, "legal_name") == ["ИП Тестовые Пельмени"]

    def test_goods_receipt_does_not_join_fiscal_identity(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        fiscal = ensure_vendor_identity(
            db,
            vendor_name="Тестовые Пельмени",
            legal_name="ИП Тестовые Пельмени",
            tax_id="123456789012",
        )
        goods = ensure_vendor_identity(
            db, vendor_name="Вареничная Альфа", legal_name="ИП Тестовые Пельмени"
        )
        assert not _linked(goods, fiscal)
        assert _values(db, fiscal, "name") == ["Тестовые Пельмени"]

    def test_sole_trader_initials_without_tax_id_do_not_link(self, db):
        """Initials vs full name is a formation signal, not an identity link."""
        from alibi.identities.matching import ensure_vendor_identity

        bill = ensure_vendor_identity(
            db, vendor_name="Кафе Тест", legal_name="ИП Иванов П.С."
        )
        slip = ensure_vendor_identity(
            db,
            vendor_name="ИП Иванов Пётр Сергеевич",
            legal_name="ИП Иванов Пётр Сергеевич",
        )
        assert not _linked(bill, slip)

    def test_sole_trader_initials_with_same_tax_id_link(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        bill = ensure_vendor_identity(
            db, vendor_name="ИП Иванов П.С.", tax_id="KZ000000000017"
        )
        slip = ensure_vendor_identity(
            db, vendor_name="ИП Иванов Пётр Сергеевич", tax_id="000000000017"
        )
        assert bill == slip

    def test_other_sole_trader_with_same_surname_stays_separate(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(db, vendor_name="ИП Иванов Пётр Сергеевич")
        b = ensure_vendor_identity(db, vendor_name="ИП Иванов Алексей Сергеевич")
        c = ensure_vendor_identity(db, vendor_name="ИП Иванов А.С.")
        assert not (_linked(a, b) or _linked(b, c) or _linked(a, c))

    def test_same_legal_name_with_different_tax_ids_stays_separate(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(
            db, vendor_name="Brand One", legal_name="ООО Ромашка", tax_id="111111111111"
        )
        b = ensure_vendor_identity(
            db, vendor_name="Brand Two", legal_name="ООО Ромашка", tax_id="999999999999"
        )
        assert a != b

    def test_payment_intermediary_legal_name_does_not_link_merchants(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(
            db, vendor_name="Shop Alpha", legal_name="JCC PAYMENT SYSTEMS LTD"
        )
        b = ensure_vendor_identity(
            db, vendor_name="Shop Beta", legal_name="JCC PAYMENT SYSTEMS LTD"
        )
        assert not _linked(a, b)


class TestLegalNameNeedsCorroboration:
    """A legal name links a document to an identity only with a second signal,
    never through a plain name member, and never when it is only a legal form."""

    @pytest.mark.parametrize("header", ['ООО "Василёк"', "ООО Василёк"])
    def test_receipt_headed_by_legal_name_with_other_tax_id_stays_separate(
        self, db, header
    ):
        from alibi.identities.matching import ensure_vendor_identity

        bakery = ensure_vendor_identity(
            db,
            vendor_name="Пекарня Один",
            legal_name='ООО "Василёк"',
            tax_id="000000000011",
        )
        other = ensure_vendor_identity(db, vendor_name=header, tax_id="000000000022")
        assert other != bakery
        assert [
            m["value"] for m in store.get_members_by_type(db, bakery, "tax_id")
        ] == ["000000000011"]

    def test_shared_legal_name_without_tax_id_does_not_link(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        one = ensure_vendor_identity(
            db,
            vendor_name="Пекарня Один",
            legal_name='ООО "Василёк"',
            tax_id="000000000011",
        )
        two = ensure_vendor_identity(
            db, vendor_name="Пекарня Два", legal_name='ООО "Василёк"'
        )
        assert one != two

    @pytest.mark.parametrize("legal", ["ООО", "ИП", "ТОО", "LTD"])
    def test_generic_legal_name_never_links(self, db, legal):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(db, vendor_name="Shop Alpha", legal_name=legal)
        b = ensure_vendor_identity(db, vendor_name="Shop Beta", legal_name=legal)
        assert not _linked(a, b)

    def test_initials_identity_does_not_absorb_other_people(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        ids = [
            ensure_vendor_identity(
                db, vendor_name="Кафе Гамма", legal_name="ИП Сидоров И.И."
            ),
            ensure_vendor_identity(db, vendor_name="ИП Сидоров Илья Ильич"),
            ensure_vendor_identity(db, vendor_name="ИП Сидоров Иван Игоревич"),
            ensure_vendor_identity(db, vendor_name="ИП Сидоров Игорь"),
        ]
        assert not any(_linked(x, y) for i, x in enumerate(ids) for y in ids[i + 1 :])


def _linked(a: str | None, b: str | None) -> bool:
    """Whether two documents were resolved to one identity."""
    return a is not None and a == b


def _values(db, identity_id: str, member_type: str) -> list[str]:
    return sorted(
        m["value"] for m in store.get_members_by_type(db, identity_id, member_type)
    )


class TestNoLaunderingThroughLegalNames:
    """A document linked through a legal name must not hand its own names to the
    identity, and a name never links across differing tax ids."""

    def test_legal_name_link_adds_no_names_and_no_foreign_tax_ids(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        bakery = ensure_vendor_identity(
            db,
            vendor_name="Пекарня Один",
            legal_name='ООО "Василёк"',
            tax_id="111111111111",
        )
        ensure_vendor_identity(db, vendor_name="ВАСИЛЁК")
        other = ensure_vendor_identity(db, vendor_name="Василёк", tax_id="222222222222")
        other2 = ensure_vendor_identity(
            db, vendor_name="ООО Василёк", tax_id="333333333333"
        )
        assert bakery not in (other, other2)
        assert _values(db, bakery, "name") == ["Пекарня Один"]
        assert _values(db, bakery, "tax_id") == ["111111111111"]

    @pytest.mark.parametrize("header", ["Кофейня Тест", "КОФЕЙНЯ ТЕСТ"])
    def test_same_trade_name_with_other_tax_id_stays_separate(self, db, header):
        from alibi.identities.matching import ensure_vendor_identity

        first = ensure_vendor_identity(
            db, vendor_name="Кофейня Тест", tax_id="111111111111"
        )
        second = ensure_vendor_identity(db, vendor_name=header, tax_id="987654321000")
        assert first != second
        assert _values(db, first, "tax_id") == ["111111111111"]

    def test_trade_name_vs_legal_name_without_any_tax_id_does_not_link(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        bakery = ensure_vendor_identity(
            db, vendor_name="Пекарня Один", legal_name='ООО "Василёк"'
        )
        slip = ensure_vendor_identity(db, vendor_name="Василёк")
        assert not _linked(slip, bakery)

    def test_legal_name_document_with_tax_id_skips_trade_only_identity(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        shop = ensure_vendor_identity(db, vendor_name="Ромашка", source="user")
        cafe = ensure_vendor_identity(
            db,
            vendor_name="Кафе Бета",
            legal_name="ООО Ромашка",
            tax_id="444444444444",
        )
        assert cafe != shop
        assert _values(db, shop, "name") == ["Ромашка"]


class TestDocumentMustCarryTheLink:
    def test_trade_name_without_tax_id_skips_identity_legal_name(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        bakery = ensure_vendor_identity(
            db,
            vendor_name="Пекарня Один",
            legal_name="ООО Ромашка",
            tax_id="111111111111",
        )
        assert bakery is not None
        assert matching.find_vendor_identity(db, vendor_name="Ромашка") is None
        shop = ensure_vendor_identity(db, vendor_name="Ромашка")
        assert shop is not None and shop != bakery

    def test_name_only_vendor_key_is_not_a_registration(self, db):
        seeded = store.create_identity(db, "vendor", "Кофейня Тест")
        store.add_member(db, seeded, "name", "Кофейня Тест")
        store.add_member(db, seeded, "vendor_key", "noid_0123456789")
        found = matching.find_vendor_identity(
            db, vendor_name="Кофейня Тест", registration="111111111111"
        )
        assert found is not None and found["id"] == seeded

    def test_unregistered_document_never_joins_registered_identity(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        first = ensure_vendor_identity(
            db, vendor_name="Кофейня Тест", tax_id="111111111111"
        )
        unregistered = ensure_vendor_identity(db, vendor_name="Кофейня Тест")
        assert first is not None and unregistered is not None
        assert unregistered != first
        assert _values(db, first, "tax_id") == ["111111111111"]

    def test_same_tax_id_links_whatever_the_names(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        first = ensure_vendor_identity(
            db, vendor_name="Кофейня Тест", tax_id="111111111111"
        )
        second = ensure_vendor_identity(
            db, vendor_name="ООО Другое Имя", tax_id="111111111111"
        )
        assert first == second


class TestNameOnlyIdentities:
    """Documents without a tax id share name-only identities, kept apart from
    registered ones in both directions."""

    def test_same_unregistered_cafe_twice_shares_one_identity(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        first = ensure_vendor_identity(db, vendor_name="Кофейня Тест")
        second = ensure_vendor_identity(db, vendor_name="КОФЕЙНЯ ТЕСТ")
        assert first is not None and first == second

    def test_unregistered_and_registered_same_name_are_two_identities(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        name_only = ensure_vendor_identity(db, vendor_name="Ромашка")
        registered = ensure_vendor_identity(
            db, vendor_name="Ромашка", tax_id="111111111111"
        )
        assert name_only is not None and registered is not None
        assert name_only != registered

    def test_name_only_identity_is_not_upgraded_with_a_tax_id(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        name_only = ensure_vendor_identity(db, vendor_name="Ромашка")
        ensure_vendor_identity(db, vendor_name="Ромашка", tax_id="111111111111")
        ensure_vendor_identity(db, vendor_name="Ромашка")
        for member_type in ("tax_id", "vat_number", "vendor_key"):
            assert _values(db, name_only, member_type) == []

    @pytest.mark.parametrize("name", ["ООО Торговый дом", "Магазин", "ИП"])
    def test_generic_name_gets_no_identity(self, db, name):
        from alibi.identities.matching import ensure_vendor_identity

        assert ensure_vendor_identity(db, vendor_name=name) is None


class TestChecksumGuardsFuzzyVat:
    """Two checksum-valid ids that differ are two vendors; fuzzy VAT matching
    is only for an OCR misread (an id that fails its checksum)."""

    def test_two_valid_tax_ids_never_fuzzy_match(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(db, vendor_name="ООО Ромашка", tax_id="0099123457")
        b = ensure_vendor_identity(db, vendor_name="ООО Ромашка", tax_id="0099123425")
        assert a != b
        assert _values(db, a, "tax_id") == ["0099123457"]

    def test_misread_tax_id_joins_but_is_not_stored(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        a = ensure_vendor_identity(db, vendor_name="Кафе Лаванда", tax_id="0099123457")
        b = ensure_vendor_identity(db, vendor_name="Кафе Лаванда", tax_id="0099123454")
        assert a == b
        assert _values(db, a, "tax_id") == ["0099123457"]

    def test_misread_ids_do_not_drift(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        ids = [
            ensure_vendor_identity(db, vendor_name="Кафе Лаванда", tax_id=t)
            for t in ("0099123457", "0779123457", "0779813487")
        ]
        assert ids[0] == ids[1]
        assert ids[2] != ids[0]

    def test_misread_of_registered_id_skips_name_only_namesake(self, db):
        from alibi.identities.matching import ensure_vendor_identity

        registered = ensure_vendor_identity(
            db, vendor_name="Кафе Лаванда", tax_id="0099123457"
        )
        name_only = ensure_vendor_identity(db, vendor_name="Кафе Лаванда")
        misread = ensure_vendor_identity(
            db, vendor_name="Кафе Лаванда", tax_id="0099123454"
        )
        assert name_only != registered
        assert misread == registered

    def test_registered_ensure_skips_legal_name_scan(self, db, monkeypatch):
        from alibi.identities.matching import ensure_vendor_identity

        def _fail(*args, **kwargs):
            raise AssertionError("legal-name scan on a registered ensure")

        monkeypatch.setattr(matching, "_find_by_legal_name", _fail)
        assert ensure_vendor_identity(
            db,
            vendor_name="Кафе Лаванда",
            legal_name="ООО Лаванда",
            tax_id="0099123457",
        )
