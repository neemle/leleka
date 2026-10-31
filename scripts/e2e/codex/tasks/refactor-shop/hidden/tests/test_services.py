import unittest
from datetime import date
from decimal import Decimal

from helpers import order_with
from shop.currency import fmt_money, fmt_pct, money
from shop.customers import load_customers
from shop.inventory import Inventory, OutOfStock, low_stock, reserve_order
from shop.loyalty import points_for_order, redeem_value
from shop.notifications import low_stock_alert, order_confirmation
from shop.returns import can_return, refund_amount
from shop.sample import CUSTOMERS_CSV, STOCK, load_demo
from shop.storage import dump_orders, parse_orders
from shop.validation import ValidationError, ensure_valid, validate_order


class CurrencyTests(unittest.TestCase):
    def test_money_rounds_half_up(self):
        self.assertEqual(money("2.675"), Decimal("2.68"))
        self.assertEqual(money(Decimal("0.005")), Decimal("0.01"))

    def test_formatting(self):
        self.assertEqual(fmt_money(Decimal("1234567.5")), "1,234,567.50")
        self.assertEqual(fmt_pct(Decimal("0.195")), "19.5%")


class InventoryTests(unittest.TestCase):
    def test_reserve_and_release(self):
        inv = Inventory({"P-100": 10})
        inv.reserve("P-100", 4)
        self.assertEqual(inv.available("P-100"), 6)
        inv.release("P-100", 10)
        self.assertEqual(inv.available("P-100"), 10)

    def test_cannot_reserve_more_than_available(self):
        inv = Inventory({"P-100": 3})
        with self.assertRaises(OutOfStock):
            inv.reserve("P-100", 4)
        self.assertEqual(inv.available("P-100"), 3)

    def test_ship_reduces_stock(self):
        inv = Inventory({"P-100": 5})
        inv.reserve("P-100", 2)
        inv.ship("P-100", 2)
        self.assertEqual((inv.stock["P-100"], inv.available("P-100")), (3, 3))

    def test_low_stock_default_threshold(self):
        _c, _o, inv = load_demo()
        self.assertEqual(low_stock(inv), ["P-104", "P-108", "P-109"])

    def test_low_stock_custom_threshold(self):
        inv = Inventory(STOCK)
        self.assertEqual(low_stock(inv, 3), ["P-104", "P-109"])
        self.assertEqual(low_stock(inv, 0), [])

    def test_reserve_order_is_all_or_nothing(self):
        inv = Inventory({"P-100": 5, "P-101": 1})
        order = order_with([("P-100", 2), ("P-101", 2)])
        with self.assertRaises(OutOfStock):
            reserve_order(inv, order)
        self.assertEqual(inv.available("P-100"), 5)
        reserve_order(inv, order_with([("P-100", 2), ("P-101", 1)]))
        self.assertEqual(inv.available("P-100"), 3)


class LoyaltyTests(unittest.TestCase):
    def test_points_follow_tier(self):
        _c, orders, _inv = load_demo()
        self.assertEqual([points_for_order(o) for o in orders[:3]], [176, 85, 124])

    def test_points_are_truncated(self):
        _c, orders, _inv = load_demo()
        self.assertEqual(points_for_order(orders[4]), 214)

    def test_redeem_value(self):
        self.assertEqual(redeem_value(176), Decimal("1.76"))
        self.assertEqual(redeem_value(0), Decimal("0.00"))


class ReturnTests(unittest.TestCase):
    def setUp(self):
        _c, self.orders, _inv = load_demo()

    def test_window_is_thirty_days(self):
        order = self.orders[0]
        self.assertTrue(can_return(order, date(2024, 4, 3)))
        self.assertFalse(can_return(order, date(2024, 4, 4)))

    def test_cancelled_and_undated_orders_cannot_be_returned(self):
        order = order_with([("P-100", 1)], placed_on=None)
        self.assertFalse(can_return(order, date(2024, 3, 2)))
        dated = order_with([("P-100", 1)])
        dated.status = "cancelled"
        self.assertFalse(can_return(dated, date(2024, 3, 2)))

    def test_refund_single_line_order(self):
        self.assertEqual(refund_amount(self.orders[6], "P-104", 1), Decimal("18.67"))

    def test_refund_share_of_multi_line_order(self):
        self.assertEqual(refund_amount(self.orders[0], "P-100", 6), Decimal("23.74"))
        self.assertEqual(refund_amount(self.orders[0], "P-105", 1), Decimal("78.27"))

    def test_refund_errors(self):
        with self.assertRaises(KeyError):
            refund_amount(self.orders[0], "P-999", 1)
        with self.assertRaises(ValueError):
            refund_amount(self.orders[0], "P-105", 2)


class StorageTests(unittest.TestCase):
    def test_parse_demo_orders(self):
        _c, orders, _inv = load_demo()
        self.assertEqual(len(orders), 8)
        self.assertEqual(orders[0].placed_on, date(2024, 3, 4))
        self.assertEqual(orders[1].placed_on, date(2024, 3, 5))
        self.assertEqual([len(o.lines) for o in orders], [2, 2, 1, 2, 2, 2, 1, 2])

    def test_dump_and_parse_round_trip(self):
        customers, orders, _inv = load_demo()
        text = dump_orders(orders)
        self.assertEqual(text.splitlines()[0], "O-1001;c001;P-100:12,P-105:1;WELCOME10;DE;2024-03-04")
        again = parse_orders(text, customers)
        self.assertEqual(again, orders)

    def test_unknown_customer(self):
        customers = load_customers(CUSTOMERS_CSV)
        with self.assertRaises(KeyError):
            parse_orders("O-1; c999; P-100:1; ; DE; 2024-03-01", customers)

    def test_bad_order_date(self):
        customers = load_customers(CUSTOMERS_CSV)
        with self.assertRaises(ValueError):
            parse_orders("O-1; c001; P-100:1; ; DE; 31.02.2024", customers)

    def test_both_date_styles(self):
        customers = load_customers(CUSTOMERS_CSV)
        orders = parse_orders("O-1; c001; P-100:1; ; DE; 3.4.2024\nO-2; c001; P-100:1; ; DE; 2024-04-03", customers)
        self.assertEqual(orders[0].placed_on, orders[1].placed_on)


class ValidationTests(unittest.TestCase):
    def test_valid_order(self):
        self.assertEqual(validate_order(order_with([("P-100", 2)])), [])

    def test_empty_order(self):
        self.assertEqual(validate_order(order_with([])), ["order has no lines"])

    def test_quantity_limit(self):
        problems = validate_order(order_with([("P-100", 101)]))
        self.assertEqual(problems, ["P-100: quantity 101 exceeds 100"])
        self.assertEqual(validate_order(order_with([("P-100", 100)])), [])

    def test_inactive_product_and_country(self):
        problems = validate_order(order_with([("P-112", 1)], country="BR"))
        self.assertEqual(problems, ["P-112: product is not active", "unknown country: BR"])

    def test_malformed_coupon(self):
        problems = validate_order(order_with([("P-100", 1)], coupon="10-OFF"))
        self.assertEqual(problems, ["malformed coupon: 10-OFF"])

    def test_ensure_valid_raises(self):
        with self.assertRaises(ValidationError):
            ensure_valid(order_with([]))
        ensure_valid(order_with([("P-100", 1)]))


class NotificationTests(unittest.TestCase):
    def test_confirmation_text(self):
        _c, orders, _inv = load_demo()
        text = order_confirmation(orders[2])
        self.assertEqual(
            text.splitlines(),
            [
                "Dear Joe Smith,",
                "",
                "thank you for your order O-1003.",
                "  1x Office chair",
                "Total: 132.68 EUR",
                "Coupon applied: SAVE5",
            ],
        )

    def test_low_stock_alert(self):
        self.assertEqual(low_stock_alert([]), "")
        self.assertEqual(low_stock_alert(["P-104", "P-109"]), "Low stock: Wireless mouse, Office chair")


if __name__ == "__main__":
    unittest.main()
