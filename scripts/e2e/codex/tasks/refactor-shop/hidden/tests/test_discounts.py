import unittest
from decimal import Decimal

from helpers import order_with
from shop.discounts import describe_discount, discount_for_order
from shop.sample import load_demo


class DiscountTests(unittest.TestCase):
    def test_volume_discount_on_large_line(self):
        order = order_with([("P-100", 10)])
        self.assertEqual(discount_for_order(order), Decimal("2.25"))
        self.assertEqual(describe_discount(order), "volume 2.25")

    def test_no_volume_discount_below_ten(self):
        order = order_with([("P-100", 9)])
        self.assertEqual(discount_for_order(order), Decimal("0"))
        self.assertEqual(describe_discount(order), "none")

    def test_gold_tier_discount(self):
        order = order_with([("P-105", 1)], tier="gold")
        self.assertEqual(discount_for_order(order), Decimal("6.23"))
        self.assertEqual(describe_discount(order), "tier 6.23")

    def test_platinum_tier_discount(self):
        order = order_with([("P-102", 2)], tier="platinum")
        self.assertEqual(discount_for_order(order), Decimal("4.98"))

    def test_percent_coupon_after_tier(self):
        order = order_with([("P-102", 2)], tier="silver", coupon="WELCOME10")
        self.assertEqual(discount_for_order(order), Decimal("6.32"))
        self.assertEqual(describe_discount(order), "tier 1.49, coupon 4.83")

    def test_coupon_code_is_case_insensitive(self):
        order = order_with([("P-107", 4)], coupon="welcome10")
        self.assertEqual(discount_for_order(order), Decimal("5.68"))

    def test_flat_coupon_needs_minimum_subtotal(self):
        order = order_with([("P-100", 2)], coupon="SAVE5")
        self.assertEqual(discount_for_order(order), Decimal("0"))

    def test_flat_coupon_applies_over_minimum(self):
        order = order_with([("P-107", 4)], coupon="SAVE5")
        self.assertEqual(discount_for_order(order), Decimal("5.00"))

    def test_unknown_coupon_is_ignored(self):
        order = order_with([("P-107", 4)], coupon="NOPE50")
        self.assertEqual(discount_for_order(order), Decimal("0"))

    def test_all_discounts_combined(self):
        _customers, orders, _inv = load_demo()
        order = orders[0]
        self.assertEqual(order.order_id, "O-1001")
        self.assertEqual(discount_for_order(order), Decimal("25.57"))
        self.assertEqual(describe_discount(order), "volume 2.70, tier 9.82, coupon 13.05")

    def test_bulk_coupon_with_silver_tier(self):
        _customers, orders, _inv = load_demo()
        order = orders[4]
        self.assertEqual(describe_discount(order), "tier 5.93, coupon 20.00")


if __name__ == "__main__":
    unittest.main()
