import unittest
from decimal import Decimal

from helpers import customer, run_cli
from shop.analytics import (
    average_order_value,
    best_customers,
    orders_between,
    repeat_customer_ids,
    revenue_by_month,
    top_products,
)
from shop.cart import Cart
from shop.export import column_sums, orders_to_csv
from shop.sample import load_demo


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        _c, self.orders, _inv = load_demo()

    def test_revenue_by_month(self):
        self.assertEqual(revenue_by_month(self.orders), {"2024-03": Decimal("801.77")})

    def test_orders_between_mixed_date_styles(self):
        picked = orders_between(self.orders, "2024-03-05", "08.03.2024")
        self.assertEqual([o.order_id for o in picked], ["O-1002", "O-1003", "O-1004", "O-1005"])

    def test_orders_between_empty_window(self):
        self.assertEqual(orders_between(self.orders, "2025-01-01", "2025-01-31"), [])

    def test_top_products(self):
        self.assertEqual(top_products(self.orders), [("P-101", 20), ("P-100", 14), ("P-103", 4)])
        self.assertEqual(len(top_products(self.orders, 5)), 5)

    def test_average_order_value(self):
        self.assertEqual(average_order_value(self.orders), Decimal("100.22"))
        self.assertEqual(average_order_value([]), Decimal("0.00"))

    def test_best_customers_by_spend_with_tax(self):
        best = best_customers(self.orders, 2)
        self.assertEqual(best, [("c005", Decimal("171.57")), ("c001", Decimal("160.49"))])

    def test_repeat_customers(self):
        self.assertEqual(repeat_customer_ids(self.orders), ["c001", "c003"])


class ExportTests(unittest.TestCase):
    def test_csv_export(self):
        _c, orders, _inv = load_demo()
        lines = orders_to_csv(orders).splitlines()
        self.assertEqual(lines[0], "order_id,customer,date,subtotal,discount,tax,shipping,total")
        self.assertEqual(lines[1], "O-1001,c001,2024-03-04,143.00,25.57,22.31,0.00,139.74")
        self.assertEqual(lines[5], "O-1005,c005,2024-03-08,197.50,25.93,0.00,0.00,171.57")
        self.assertEqual(len(lines), 9)

    def test_column_sums(self):
        _c, orders, _inv = load_demo()
        self.assertEqual(
            column_sums(orders),
            {
                "subtotal": Decimal("727.61"),
                "discount": Decimal("70.79"),
                "tax": Decimal("80.45"),
                "shipping": Decimal("64.50"),
                "total": Decimal("801.77"),
            },
        )

    def test_cli_export_matches_function(self):
        _c, orders, _inv = load_demo()
        self.assertEqual(run_cli("export"), (0, orders_to_csv(orders)))

    def test_cli_stats(self):
        code, out = run_cli("stats")
        self.assertEqual(code, 0)
        self.assertEqual(
            out.splitlines(),
            ["2024-03  801.77", "average order 100.22", "top products: P-101 x20, P-100 x14, P-103 x4"],
        )


class CartTests(unittest.TestCase):
    def test_estimate_matches_order_total(self):
        cart = Cart(customer(tier="gold"), coupon="WELCOME10")
        cart.add("P-100", 12)
        cart.add("P-105")
        self.assertEqual(cart.count(), 13)
        self.assertEqual(
            cart.estimate(),
            {
                "net": Decimal("117.43"),
                "tax": Decimal("22.31"),
                "shipping": Decimal("0.00"),
                "total": Decimal("139.74"),
            },
        )

    def test_estimate_with_shipping(self):
        cart = Cart(customer(country="US"))
        cart.add("P-103")
        self.assertEqual(cart.estimate()["total"], Decimal("21.98"))

    def test_remove_and_unknown_sku(self):
        cart = Cart(customer())
        cart.add("P-100", 2)
        self.assertTrue(cart.remove("P-100"))
        self.assertFalse(cart.remove("P-100"))
        with self.assertRaises(KeyError):
            cart.add("P-999")

    def test_to_order_sorts_lines_by_sku(self):
        cart = Cart(customer())
        cart.add("P-105")
        cart.add("P-100", 3)
        order = cart.to_order("C-1")
        self.assertEqual([(l.product.sku, l.qty) for l in order.lines], [("P-100", 3), ("P-105", 1)])


if __name__ == "__main__":
    unittest.main()
