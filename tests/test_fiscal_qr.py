"""Tests for fiscal QR parsing and reconciliation (RU FNS, KZ OFD, AT RKSV)."""

from decimal import Decimal

from alibi.extraction.fiscal_qr import parse_fiscal_qr, reconcile_fiscal_qr

RU_QR = "t=20260115T0930&s=1234.50&fn=9999000011112222&i=4321&fp=1111222233&n=1"
KZ_QR = "http://consumer.oofd.kz?i=1000000001&f=010100000001&s=987.00&t=20260220T141500"
AT_QR = (
    "_R1-AT1_Kasse01_R1000001_2026-03-10T11:20:00_0,00_25,00_0,00_0,00_0,00_"
    "AAAAAAAAAAAAAAAAAAAAAA==_0000000_AAAAA"
)


class TestParseFiscalQR:
    def test_russia_fns(self) -> None:
        qr = parse_fiscal_qr(RU_QR)
        assert qr is not None
        assert qr.country == "RU"
        assert qr.total == Decimal("1234.50")
        assert (
            qr.timestamp is not None
            and qr.timestamp.isoformat() == "2026-01-15T09:30:00"
        )
        assert qr.ids == {"fn": "9999000011112222", "i": "4321", "fp": "1111222233"}
        assert qr.operation == "sale"

    def test_russia_refund_operation(self) -> None:
        qr = parse_fiscal_qr(RU_QR.replace("n=1", "n=2"))
        assert qr is not None and qr.operation == "sale_refund"

    def test_kazakhstan_ofd(self) -> None:
        qr = parse_fiscal_qr(KZ_QR)
        assert qr is not None
        assert qr.country == "KZ"
        assert qr.total == Decimal("987.00")
        assert qr.to_dict()["date"] == "2026-02-20"
        assert qr.to_dict()["time"] == "14:15"

    def test_austria_rksv_sums_tax_rate_amounts(self) -> None:
        qr = parse_fiscal_qr(AT_QR)
        assert qr is not None
        assert qr.country == "AT"
        assert qr.total == Decimal("25.00")
        assert qr.ids["receipt"] == "R1000001"

    def test_payment_links_are_not_fiscal(self) -> None:
        assert parse_fiscal_qr("https://food.kaspi.kz/d32d848d?extorderid=e1f7") is None
        assert parse_fiscal_qr("https://homebank.kz/payments/halykqr/lifestyle") is None
        assert parse_fiscal_qr("77140030640017") is None


class TestReconcileFiscalQR:
    def test_wrong_total_and_date_replaced_with_audit(self) -> None:
        ext = {
            "total": 436.0,
            "date": "2026-01-10",
            "fiscal_qr": parse_fiscal_qr(RU_QR).to_dict(),  # type: ignore[union-attr]
        }
        reconcile_fiscal_qr(ext)
        assert ext["total"] == 1234.5
        assert ext["date"] == "2026-01-15"
        assert ext["time"] == "09:30"
        assert ext["fiscal_qr"]["applied"] == {
            "total_was": 436.0,
            "date_was": "2026-01-10",
        }

    def test_matching_values_untouched_and_idempotent(self) -> None:
        ext = {
            "total": 987.0,
            "date": "2026-02-20",
            "fiscal_qr": parse_fiscal_qr(KZ_QR).to_dict(),  # type: ignore[union-attr]
        }
        reconcile_fiscal_qr(ext)
        reconcile_fiscal_qr(ext)
        assert ext["total"] == 987.0
        assert "applied" not in ext["fiscal_qr"]

    def test_no_qr_is_noop(self) -> None:
        ext = {"total": 1.0}
        reconcile_fiscal_qr(ext)
        assert ext == {"total": 1.0}
