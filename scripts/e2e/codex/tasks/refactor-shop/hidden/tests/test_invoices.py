import unittest
from datetime import date
from decimal import Decimal

from helpers import order_with
from shop.invoices import build_invoice, format_invoice, invoice_number, is_overdue
from shop.sample import load_demo


class InvoiceTests(unittest.TestCase):
    def setUp(self):
        _customers, self.orders, _inv = load_demo()

    def test_number_comes_from_order_id(self):
        self.assertEqual(invoice_number(self.orders[1]), "INV-01002")
        self.assertEqual(invoice_number(order_with([], order_id="X-77")), "INV-00077")

    def test_amounts_with_international_shipping(self):
        inv = build_invoice(self.orders[1])
        self.assertEqual(inv.subtotal, Decimal("70.77"))
        self.assertEqual(inv.discount, Decimal("2.12"))
        self.assertEqual(inv.tax, Decimal("13.73"))
        self.assertEqual(inv.shipping, Decimal("14.50"))
        self.assertEqual(inv.total, Decimal("96.88"))

    def test_amounts_with_free_shipping(self):
        inv = build_invoice(self.orders[0])
        self.assertEqual(
            (inv.subtotal, inv.discount, inv.tax, inv.shipping, inv.total),
            (Decimal("143.00"), Decimal("25.57"), Decimal("22.31"), Decimal("0"), Decimal("139.74")),
        )

    def test_tax_exempt_customer(self):
        inv = build_invoice(self.orders[4])
        self.assertEqual(inv.tax, Decimal("0"))
        self.assertEqual(inv.total, Decimal("171.57"))

    def test_every_demo_invoice_total(self):
        totals = [str(build_invoice(o).total) for o in self.orders]
        self.assertEqual(
            totals,
            ["139.74", "96.88", "132.68", "96.54", "171.57", "105.50", "27.25", "31.61"],
        )

    def test_dates(self):
        inv = build_invoice(self.orders[1])
        self.assertEqual((inv.issued, inv.due), ("2024-03-05", "2024-03-19"))
        later = build_invoice(self.orders[1], issued=date(2024, 12, 20))
        self.assertEqual((later.issued, later.due), ("2024-12-20", "2025-01-03"))

    def test_order_without_date_is_rejected(self):
        order = order_with([("P-100", 1)], placed_on=None)
        with self.assertRaises(ValueError):
            build_invoice(order)

    def test_rows(self):
        inv = build_invoice(self.orders[0])
        self.assertEqual(inv.rows, [("P-100", 12, Decimal("54.00")), ("P-105", 1, Decimal("89.00"))])

    def test_formatted_invoice(self):
        text = format_invoice(build_invoice(self.orders[0]))
        self.assertEqual(
            text.splitlines(),
            [
                "Invoice INV-01001 for Anna Becker",
                "  P-100  x12       54.00",
                "  P-105  x1        89.00",
                "  subtotal 143.00",
                "  discount -25.57",
                "  tax 22.31",
                "  shipping 0.00",
                "  TOTAL 139.74 EUR, due 2024-03-18",
            ],
        )

    def test_no_discount_line_without_discount(self):
        text = format_invoice(build_invoice(self.orders[7]))
        self.assertNotIn("discount", text)

    def test_overdue_accepts_several_date_styles(self):
        inv = build_invoice(self.orders[0])
        self.assertEqual(inv.due, "2024-03-18")
        self.assertFalse(is_overdue(inv, "2024-03-18"))
        self.assertTrue(is_overdue(inv, "2024-03-19"))
        self.assertTrue(is_overdue(inv, "2024/03/20"))

    def test_overdue_rejects_garbage(self):
        inv = build_invoice(self.orders[0])
        with self.assertRaises(ValueError):
            is_overdue(inv, "yesterday")


if __name__ == "__main__":
    unittest.main()
