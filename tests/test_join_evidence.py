"""Receipt and card-slip pairing on printed evidence (round 8, joins stream).

Synthetic summaries only. Covers: a day OCR misread by one (O3), a pair beyond
its date tolerance (X-2), same payment under two names (X-4), and the known
join limits that printed evidence can separate (R7.4: other branch, the
nearer of two look-alike slips, a tipped slip taken by another shop's bill).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from alibi.clouds.collapse import try_collapse
from alibi.clouds.formation import (
    BundleSummary,
    _misdated_pair,
    _score_match,
    find_cloud_for_bundle,
    find_tipped_slip_for_receipt,
    tip_between,
)
from alibi.db.models import BundleType, Cloud, CloudStatus, FactStatus

VAT = "CY10431313S"
RECEIPT = BundleType.BASKET
SLIP = BundleType.PAYMENT_RECORD


def _s(
    bid: str,
    btype: BundleType,
    day: str,
    time: str | None,
    *,
    amount: str = "6.80",
    key: str | None = VAT,
    name: str = "Cafe Sample",
    card: bool | None = None,
    cloud: str | None = None,
    **kw,
) -> BundleSummary:
    """A summary; receipts print a card payment of the total unless told not to."""
    if card is None:
        card = btype == RECEIPT
    norm = name.lower().replace(" ", "")
    return BundleSummary(
        bundle_id=bid,
        bundle_type=btype,
        vendor=name,
        vendor_normalized=norm,
        vendor_key=key,
        amount=Decimal(amount),
        event_date=date.fromisoformat(day),
        event_time=time,
        card_paid=Decimal(amount) if card else None,
        has_payment=card,
        cloud_id=cloud,
        **kw,
    )


def _joins(new: BundleSummary, *existing: BundleSummary) -> bool:
    return not find_cloud_for_bundle(new, list(existing)).is_new_cloud


# ---------------------------------------------------------------------------
# O3: one payment, the day misread by one
# ---------------------------------------------------------------------------


class TestMisdatedPair:
    def test_seconds_within_90s_pair(self) -> None:
        r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1")
        s = _s("s", SLIP, "2026-11-15", "14:05:41")
        assert _joins(s, r)
        assert _score_match(s, r)[0] > Decimal("0.5")

    def test_same_card_last4_is_no_proof_of_one_payment(self) -> None:
        """A habitual coffee on one card: the 14th's receipt (its slip not
        photographed) must not take the 15th's slip."""
        r = _s("r", RECEIPT, "2026-11-14", "08:31", cloud="c1", card_last4="4242")
        s = _s("s", SLIP, "2026-11-15", "08:33", card_last4="4242", amount="3.00")
        r.amount = r.card_paid = Decimal("3.00")
        assert not _misdated_pair(r, s)
        assert not _joins(s, r)

    def test_same_auth_code_pairs(self) -> None:
        r = _s("r", RECEIPT, "2026-11-14", "14:05", cloud="c1", auth_code="A12345")
        s = _s("s", SLIP, "2026-11-15", "14:09", auth_code="a-12345")
        assert _joins(s, r)

    def test_slip_six_seconds_before_receipt_pairs(self) -> None:
        r = _s("r", RECEIPT, "2025-11-15", "10:10:58", cloud="c1")
        s = _s("s", SLIP, "2025-11-16", "10:10:52")
        assert _joins(s, r)

    @pytest.mark.parametrize(
        "case",
        [
            "two real purchases (existing pinned test)",
            "different VAT",
            "amount differs by a cent",
            "receipt prints no card payment",
            "no seconds and no card evidence",
            "two days apart",
            "fuzzy-only VAT",
            "noid key",
            "slip five minutes before the receipt",
            "different auth codes",
            "different last4 only proves nothing but nothing pairs",
        ],
    )
    def test_stays_split(self, case: str) -> None:
        r = _s("r", RECEIPT, "2026-11-14", "08:38:14", cloud="c1")
        s = _s("s", SLIP, "2026-11-15", "08:31:59")
        if case.startswith("different VAT"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1")
            s = _s("s", SLIP, "2026-11-15", "14:05:30", key="CY10000000X")
        elif case.startswith("amount"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1")
            s = _s("s", SLIP, "2026-11-15", "14:05:30", amount="6.81")
        elif case.startswith("receipt prints no card"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1", card=False)
            s = _s("s", SLIP, "2026-11-15", "14:05:30")
        elif case.startswith("no seconds"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05", cloud="c1")
            s = _s("s", SLIP, "2026-11-15", "14:06")
        elif case.startswith("two days"):
            r = _s("r", RECEIPT, "2026-11-13", "14:05:10", cloud="c1")
            s = _s("s", SLIP, "2026-11-15", "14:05:30")
        elif case.startswith("fuzzy"):
            r = _s(
                "r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1", key="CY10431313S"
            )
            s = _s("s", SLIP, "2026-11-15", "14:05:30", key="CY10431313T")
        elif case.startswith("noid"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1", key="NOID_ab12")
            s = _s("s", SLIP, "2026-11-15", "14:05:30", key="NOID_ab12")
        elif case.startswith("slip five"):
            r = _s("r", RECEIPT, "2026-11-14", "14:10:00", cloud="c1")
            s = _s("s", SLIP, "2026-11-15", "14:05:00", card_last4="1111")
            r.card_last4 = "1111"
        elif case.startswith("different auth"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05:10", cloud="c1", auth_code="A1")
            s = _s("s", SLIP, "2026-11-15", "14:05:20", auth_code="B2")
        elif case.startswith("different last4"):
            r = _s("r", RECEIPT, "2026-11-14", "14:05", cloud="c1", card_last4="1111")
            s = _s("s", SLIP, "2026-11-15", "14:09", card_last4="2222")
        assert not _joins(s, r)

    def test_invoice_and_slip_a_day_apart_is_no_misdated_pair(self) -> None:
        inv = _s("i", BundleType.INVOICE, "2026-11-14", "14:05:10", cloud="c1")
        s = _s("s", SLIP, "2026-11-15", "14:05:30")
        assert not _misdated_pair(inv, s)

    def test_habitual_purchase_whose_own_slip_is_in_stays_two(self) -> None:
        """08:31 coffee every day: the day's receipt already holds its slip."""
        r = _s("r", RECEIPT, "2026-11-14", "08:31:50", cloud="c1")
        own = _s("s1", SLIP, "2026-11-14", "08:32:10", cloud="c1")
        tomorrow = _s("s2", SLIP, "2026-11-15", "08:31:55")
        assert not _joins(tomorrow, r, own)

    def test_receipt_of_the_slips_day_refuses_the_cloud_of_another_day(self) -> None:
        """A pair joined on equal auth codes holds the 14th's receipt and the
        15th's slip; the 15th's own receipt is a second purchase, not a member."""
        r14 = _s("r14", RECEIPT, "2026-11-14", "08:31", cloud="c1", auth_code="A1")
        s15 = _s("s15", SLIP, "2026-11-15", "08:33", cloud="c1", auth_code="A1")
        r15 = _s("r15", RECEIPT, "2026-11-15", "08:32")
        members = [r14, s15]
        result = find_cloud_for_bundle(
            r15, members, cloud_members=lambda cloud_id: members
        )
        assert result.is_new_cloud

    def test_rescan_of_one_receipt_with_a_misread_day_still_joins(self) -> None:
        """The same printed instant to the second: one document, scanned twice."""
        r15 = _s("r15", RECEIPT, "2025-11-15", "10:10:58", cloud="c1")
        s16 = _s("s16", SLIP, "2025-11-16", "10:10:52", cloud="c1")
        again = _s("r16", RECEIPT, "2025-11-16", "10:10:58")
        members = [r15, s16]
        result = find_cloud_for_bundle(
            again, members, cloud_members=lambda cloud_id: members
        )
        assert not result.is_new_cloud

    def test_same_day_candidate_beats_the_next_day_one(self) -> None:
        near = _s("r1", RECEIPT, "2026-11-14", "14:03:00", cloud="c1")
        far = _s("r2", RECEIPT, "2026-11-15", "14:06:05", cloud="c2")
        slip = _s("s", SLIP, "2026-11-14", "14:06:10")
        result = find_cloud_for_bundle(slip, [far, near])
        assert result.cloud_id == "c1"

    def test_real_purchase_across_midnight_pairs(self) -> None:
        r = _s("r", RECEIPT, "2026-11-14", "23:58", cloud="c1")
        s = _s("s", SLIP, "2026-11-15", "00:03")
        assert _joins(s, r)


def _bundle(btype: str, bid: str, value: str, vendor: str = "Cafe Sample") -> dict:
    return {
        "bundle_id": bid,
        "bundle_type": btype,
        "atoms": [
            {"atom_type": "vendor", "data": {"name": vendor, "vat_number": VAT}},
            {
                "atom_type": "amount",
                "data": {"value": "6.80", "currency": "EUR", "semantic_type": "total"},
            },
            {"atom_type": "datetime", "data": {"value": value}},
        ],
    }


class TestCollapseDate:
    def test_receipt_date_wins_in_any_bundle_order_and_fact_is_partial(self) -> None:
        receipt = _bundle("basket", "r", "2025-11-15 10:10:58")
        slip = _bundle("payment_record", "s", "2025-11-16 10:10:52")
        for bundles in ([receipt, slip], [slip, receipt]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), bundles)
            assert res.fact is not None
            assert res.fact.event_date == date(2025, 11, 15)
            assert res.fact.event_time == "10:10:58"
            assert res.fact.status == FactStatus.PARTIAL

    def test_the_day_most_documents_print_wins(self) -> None:
        """A receipt scanned twice (one day misread) and its slip."""
        bundles = [
            _bundle("basket", "r1", "2025-11-15 10:10:58"),
            _bundle("basket", "r2", "2025-11-16 10:10:58"),
            _bundle("payment_record", "s", "2025-11-16 10:10:52"),
        ]
        for order in (bundles, bundles[::-1], [bundles[1], bundles[0], bundles[2]]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), order)
            assert res.fact is not None
            assert res.fact.event_date == date(2025, 11, 16)
            assert res.fact.status == FactStatus.PARTIAL

    def test_midnight_purchase_stays_confirmed(self) -> None:
        receipt = _bundle("basket", "r", "2026-11-14 23:58:00")
        slip = _bundle("payment_record", "s", "2026-11-15 00:03:00")
        res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), [receipt, slip])
        assert res.fact is not None
        assert res.fact.status == FactStatus.CONFIRMED

    def test_fact_time_is_the_receipts_in_any_order(self) -> None:
        """Round 9: the time no longer depends on the bundle order."""
        receipt = _bundle("basket", "r", "2026-12-10 14:09:00")
        slip = _bundle("payment_record", "s", "2026-12-10 14:09:48")
        for bundles in ([receipt, slip], [slip, receipt]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), bundles)
            assert res.fact is not None
            assert res.fact.event_time == "14:09:00"

    def test_two_receipt_photos_give_the_earlier_minute(self) -> None:
        bundles = [
            _bundle("basket", "r1", "2026-12-10 18:59"),
            _bundle("basket", "r2", "2026-12-10 18:59:31"),
            _bundle("basket", "r3", "2026-12-10 19:02"),
            _bundle("payment_record", "s", "2026-12-10 18:58"),
        ]
        for order in (bundles, bundles[::-1]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), order)
            assert res.fact is not None
            assert res.fact.event_time == "18:59:31"

    def test_slip_time_when_the_receipt_prints_none(self) -> None:
        bundles = [
            _bundle("basket", "r", "2026-12-10"),
            _bundle("payment_record", "s", "2026-12-10 20:36:00"),
        ]
        for order in (bundles, bundles[::-1]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), order)
            assert res.fact is not None
            assert res.fact.event_time == "20:36:00"

    def test_a_receipt_clock_read_without_pm_gives_way(self) -> None:
        """PANCELE: the receipt prints 2:09:17 for 14:09, its slip 14:09:18."""
        bundles = [
            _bundle("basket", "r", "2026-01-19 02:09:17"),
            _bundle("basket", "r2", "2026-01-19 2:09:17"),
            _bundle("payment_record", "s", "2026-01-19 14:09:18"),
        ]
        for order in (bundles, bundles[::-1]):
            res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), order)
            assert res.fact is not None
            assert res.fact.event_time == "14:09:18"

    def test_same_day_pair_stays_confirmed(self) -> None:
        receipt = _bundle("basket", "r", "2026-11-14 10:00:00")
        slip = _bundle("payment_record", "s", "2026-11-14 10:01:00")
        res = try_collapse(Cloud(id="c", status=CloudStatus.FORMING), [slip, receipt])
        assert res.fact is not None
        assert res.fact.status == FactStatus.CONFIRMED


# ---------------------------------------------------------------------------
# X-2: a cross-type pair beyond its date tolerance
# ---------------------------------------------------------------------------


class TestCrossTypeDateVeto:
    @pytest.mark.parametrize("days", [2, 9, 119])
    def test_slip_days_after_the_receipt_does_not_join(self, days: int) -> None:
        r = _s("r", RECEIPT, "2026-02-22", None, cloud="c1")
        d = date(2026, 2, 22).toordinal() + days
        s = _s("s", SLIP, date.fromordinal(d).isoformat(), None)
        assert _score_match(s, r)[0] == Decimal("0")
        assert not _joins(s, r)

    def test_next_day_still_joins_when_untimed(self) -> None:
        r = _s("r", RECEIPT, "2026-02-22", None, cloud="c1")
        s = _s("s", SLIP, "2026-02-23", None)
        assert _joins(s, r)

    def test_invoice_paid_forty_days_later_joins(self) -> None:
        inv = _s("i", BundleType.INVOICE, "2026-01-05", None, cloud="c1")
        s = _s("s", SLIP, "2026-02-14", None)
        assert _joins(s, inv)

    def test_swapped_day_month_with_the_same_second_does_not_join(self) -> None:
        r = _s("r", RECEIPT, "2026-06-03", "12:00:11", cloud="c1")
        s = _s("s", SLIP, "2026-03-06", "12:00:11")
        assert not _joins(s, r)


# ---------------------------------------------------------------------------
# X-4: one payment under two names
# ---------------------------------------------------------------------------


class TestSamePaymentTwoNames:
    def _pair(self, slip_time: str, key: str | None = None) -> tuple:
        r = _s(
            "r", RECEIPT, "2026-06-25", "20:38:57", name="MURGAB CYPRUS LTD", cloud="c1"
        )
        r.vendor_key = key
        s = _s(
            "s", SLIP, "2026-06-25", slip_time, name="STARBUCKS GERMASOGIA", key=None
        )
        return s, r

    def test_same_second_pair_joins(self) -> None:
        s, r = self._pair("20:38:53")
        assert _joins(s, r)
        assert _score_match(s, r)[0] > Decimal("0.5")

    def test_three_minutes_apart_does_not(self) -> None:
        s, r = self._pair("20:41:57")
        assert not _joins(s, r)

    def test_no_seconds_does_not(self) -> None:
        s, r = self._pair("20:38")
        r.event_time = "20:38"
        assert not _joins(s, r)

    def test_conflicting_registrations_do_not(self) -> None:
        s, r = self._pair("20:38:53", key="CY10431313S")
        s.vendor_key = "CY10000000X"
        assert not _joins(s, r)

    def test_owner_split_identities_do_not(self) -> None:
        s, r = self._pair("20:38:53")
        s.identity_id, r.identity_id = "a", "b"
        assert not _joins(s, r)

    def test_owner_linked_label_to_another_company_does_not(self) -> None:
        """link_vendor_label put the slip's label under company Y; the
        receipt's VAT is company X's."""
        s, r = self._pair("20:38:53", key="CY10431313S")
        r.registry_identity_id, s.registry_identity_id = "X", "Y"
        assert not _joins(s, r)

    def test_one_registry_identity_only_still_joins(self) -> None:
        s, r = self._pair("20:38:53", key="CY10431313S")
        r.registry_identity_id = "X"
        assert _joins(s, r)

    def test_a_name_match_wins_over_the_nameless_one(self) -> None:
        s, r = self._pair("20:38:53")
        twin = _s(
            "r2",
            RECEIPT,
            "2026-06-25",
            "20:38:20",
            name="Starbucks Germasogia",
            key=None,
            cloud="c2",
        )
        assert find_cloud_for_bundle(s, [r, twin]).cloud_id == "c2"

    def test_two_nameless_receipts_20s_apart_pick_neither(self) -> None:
        s, r = self._pair("20:38:53")
        other = _s(
            "r2",
            RECEIPT,
            "2026-06-25",
            "20:39:17",
            name="OTHER SHOP LTD",
            key=None,
            cloud="c2",
        )
        assert find_cloud_for_bundle(s, [r, other]).is_new_cloud

    def test_nearest_of_two_wins_when_30s_nearer(self) -> None:
        s, r = self._pair("20:38:53")
        other = _s(
            "r2",
            RECEIPT,
            "2026-06-25",
            "20:39:47",
            name="OTHER SHOP LTD",
            key=None,
            cloud="c2",
        )
        assert find_cloud_for_bundle(s, [other, r]).cloud_id == "c1"


# ---------------------------------------------------------------------------
# R7.4: known join limits narrowed by printed evidence
# ---------------------------------------------------------------------------


class TestLateWindowEvidence:
    def _late(self, **slip_kw) -> tuple:
        r = _s("r", RECEIPT, "2026-06-25", "13:34:00", cloud="c1")
        s = _s("s", SLIP, "2026-06-25", "14:04:00", **slip_kw)
        return s, r

    def test_late_pair_joins_by_default(self) -> None:
        s, r = self._late()
        assert _joins(s, r)

    def test_pins_three_km_apart_split(self) -> None:
        s, r = self._late(lat=35.0, lng=33.0)
        r.lat, r.lng = 35.027, 33.0
        assert not _joins(s, r)

    def test_pins_fifty_meters_apart_join(self) -> None:
        s, r = self._late(lat=35.0, lng=33.0)
        r.lat, r.lng = 35.0004, 33.0
        assert _joins(s, r)

    def test_one_pin_only_joins(self) -> None:
        s, r = self._late(lat=35.0, lng=33.0)
        assert _joins(s, r)

    def test_differing_terminal_ids_split(self) -> None:
        s, r = self._late(terminal_id="00123456")
        r.terminal_id = "00765432"
        assert not _joins(s, r)

    def test_differing_merchant_ids_split(self) -> None:
        s, r = self._late(merchant_id="9900123")
        r.merchant_id = "9900124"
        assert not _joins(s, r)

    def test_junk_numeric_receipt_ids_of_another_width_do_not_split(self) -> None:
        """Receipts carry numeric junk as merchant/terminal id ("5941891",
        "0032607-01-2-17"): a different width is no second terminal."""
        s, r = self._late(merchant_id="77451230", terminal_id="12345678")
        r.merchant_id, r.terminal_id = "5941891", "0032607-01-2-17"
        assert _joins(s, r)

    def test_same_terminal_id_with_zeros_joins(self) -> None:
        s, r = self._late(terminal_id="00123456")
        r.terminal_id = "123456"
        assert _joins(s, r)

    def test_terminal_absent_on_one_side_joins(self) -> None:
        s, r = self._late(terminal_id="00123456")
        assert _joins(s, r)

    def test_short_till_number_is_no_terminal_evidence(self) -> None:
        s, r = self._late(terminal_id="00123456")
        r.terminal_id = "3"
        assert _joins(s, r)

    def test_in_window_pair_ignores_place_evidence(self) -> None:
        r = _s("r", RECEIPT, "2026-06-25", "13:34:00", cloud="c1", terminal_id="1111")
        s = _s("s", SLIP, "2026-06-25", "13:40:00", terminal_id="2222")
        assert _joins(s, r)


class TestNearerLookAlikeSlip:
    def test_nearer_receipt_wins_a_late_pair(self) -> None:
        r1 = _s("r1", RECEIPT, "2026-06-25", "14:00:00", cloud="c1")
        r2 = _s("r2", RECEIPT, "2026-06-25", "14:10:00", cloud="c2")
        slip = _s("s", SLIP, "2026-06-25", "14:44:00")  # 44 vs 34 min
        assert find_cloud_for_bundle(slip, [r1, r2]).cloud_id == "c2"
        slip = _s("s", SLIP, "2026-06-25", "14:36:00")  # 36 vs 26 min
        assert find_cloud_for_bundle(slip, [r2, r1]).cloud_id == "c2"

    def test_equal_auth_code_beats_the_nearer_receipt(self) -> None:
        r1 = _s("r1", RECEIPT, "2026-06-25", "14:00:00", cloud="c1", auth_code="Q77")
        r2 = _s("r2", RECEIPT, "2026-06-25", "14:10:00", cloud="c2", auth_code="Z99")
        slip = _s("s", SLIP, "2026-06-25", "14:36:00", auth_code="q77")
        assert find_cloud_for_bundle(slip, [r2, r1]).cloud_id == "c1"

    def test_penalty_never_reaches_the_threshold(self) -> None:
        r = _s("r", RECEIPT, "2026-06-25", "14:00:00")
        s = _s("s", SLIP, "2026-06-25", "14:45:00")
        assert _score_match(s, r)[0] > Decimal("0.7")


class TestTippedSlipTakenByAnotherShop:
    """find_tipped_slip_for_receipt on summaries (the DB flow is in
    test_tipped_slip_rejoin.py)."""

    def _world(self) -> tuple:
        other = _s(
            "other",
            RECEIPT,
            "2026-09-07",
            "18:13",
            amount="100.00",
            key="CY10342418C",
            name="Other Bistro",
            card=False,
            cloud="c1",
        )
        slip = _s(
            "slip",
            SLIP,
            "2026-09-07",
            "19:52",
            amount="110.00",
            name="Sample Hotel",
            key=VAT,
            cloud="c1",
        )
        slip.tip = Decimal("10.00")
        own = _s(
            "own",
            RECEIPT,
            "2026-09-07",
            "19:30",
            amount="100.00",
            name="Sample Hotel Bar",
            key=VAT,
            card=False,
        )
        own.cloud_id = "c2"
        members = {"c1": [other, slip], "c2": [own]}
        return own, slip, other, members

    def _find(self, own, existing, members):
        return find_tipped_slip_for_receipt(own, "c2", existing, lambda c: members[c])

    def test_own_receipt_takes_the_slip_back(self) -> None:
        own, slip, other, members = self._world()
        assert self._find(own, [other, slip], members) is slip

    def test_different_tip_total_does_not(self) -> None:
        own, slip, other, members = self._world()
        own.amount = Decimal("90.00")
        assert self._find(own, [other, slip], members) is None

    def test_receipt_with_its_own_slip_does_not(self) -> None:
        own, slip, other, members = self._world()
        members["c2"].append(_s("s2", SLIP, "2026-09-07", "19:31", amount="100.00"))
        assert self._find(own, [other, slip], members) is None

    def test_slip_without_registration_does_not(self) -> None:
        own, slip, other, members = self._world()
        slip.vendor_key = None
        assert self._find(own, [other, slip], members) is None

    def test_slip_not_joined_through_the_exception_does_not(self) -> None:
        own, slip, other, members = self._world()
        members["c1"] = [slip]  # the slip is alone: nothing to take it from
        assert self._find(own, [slip], members) is None

    def test_two_unpaid_own_receipts_are_ambiguous(self) -> None:
        own, slip, other, members = self._world()
        twin = _s(
            "own2",
            RECEIPT,
            "2026-09-07",
            "19:35",
            amount="100.00",
            key=VAT,
            name="Sample Hotel Bar",
            card=False,
            cloud="c3",
        )
        members["c3"] = [twin]
        assert self._find(own, [other, slip, twin], members) is None


class TestMisdatedPairAudit:
    def test_unproven_pair_stays_split_and_is_listed(self, db, tmp_path) -> None:
        from alibi.db.v2_store import find_possible_misdated_pairs
        from tests.test_tip_matching import _facts, _ingest, _receipt, _slip

        bill = _receipt("6.80", "08:38", vendor="Cafe Sample", date="2026-11-14")
        bill["vendor_vat"] = "10200300A"
        bill["payment_method"] = "visa"
        slip = _slip("6.80", "08:31", date="2026-11-15")
        slip["vendor"] = "Cafe Sample"
        slip["vendor_vat"] = "10200300A"
        _ingest(db, tmp_path, "bill", bill)
        _ingest(db, tmp_path, "slip", slip)
        assert len(_facts(db)) == 2
        (pair,) = find_possible_misdated_pairs(db)
        assert pair["amount"] == "6.80"

    def test_other_amount_or_vat_is_not_listed(self, db, tmp_path) -> None:
        from alibi.db.v2_store import find_possible_misdated_pairs
        from tests.test_tip_matching import _ingest, _receipt, _slip

        bill = _receipt("6.80", "08:38", vendor="Cafe Sample", date="2026-11-14")
        bill["vendor_vat"] = "10200300A"
        slip = _slip("6.90", "08:31", date="2026-11-15")
        slip["vendor"] = "Cafe Sample"
        slip["vendor_vat"] = "10200300A"
        _ingest(db, tmp_path, "bill", bill)
        _ingest(db, tmp_path, "slip", slip)
        assert find_possible_misdated_pairs(db) == []


class TestPaidReceiptTakesNoGuessedTip:
    """Round 9 (ESPACE VEGO): a bill that prints its own card payment of its
    total is paid; a larger slip that day is another purchase."""

    def _pair(self, paid: bool) -> tuple[BundleSummary, BundleSummary]:
        bill = _s("r", RECEIPT, "2026-04-26", "12:07", amount="34.31", card=paid)
        bill.vendor, bill.vendor_key = "ESPACE SAMPLE", None
        bill.card_paid_printed = paid  # "PAYEE PAR : VISA : $34.31"
        slip = _s("s", SLIP, "2026-04-26", "12:49", amount="44.50", key=None)
        slip.vendor = "Espace pour la vie"
        return bill, slip

    def test_paid_bill_takes_no_unprinted_tip(self) -> None:
        bill, slip = self._pair(paid=True)
        assert tip_between(slip, bill) is None

    def test_unpaid_bill_still_does(self) -> None:
        bill, slip = self._pair(paid=False)
        found = tip_between(slip, bill)
        assert found is not None and found[0] == Decimal("10.19")

    def test_printed_tip_still_pays_a_bill_printing_its_payment(self) -> None:
        bill, slip = self._pair(paid=True)
        slip.tip = Decimal("10.19")
        found = tip_between(slip, bill)
        assert found is not None and found[0] == Decimal("10.19")

    def test_card_method_without_a_printed_payment_line_still_takes_it(self) -> None:
        """A footer "We accept VISA" sets a card method, not a payment."""
        bill, slip = self._pair(paid=True)
        bill.card_paid_printed = False
        found = tip_between(slip, bill)
        assert found is not None and found[0] == Decimal("10.19")
