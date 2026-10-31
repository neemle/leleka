import unittest
from decimal import Decimal

from helpers import customer, order_with
from shop.sample import load_demo
from shop.shipping import is_free_shipping, shipping_cost
from shop.tax import rate_for, tax_breakdown, tax_for_order


class TaxTests(unittest.TestCase):
    def test_default_rate(self):
        self.assertEqual(rate_for("DE"), Decimal("0.19"))
        self.assertEqual(rate_for("BR"), Decimal("0.19"))

    def test_regional_rates(self):
        self.assertEqual(rate_for("FR"), Decimal("0.20"))
        self.assertEqual(rate_for("US"), Decimal("0.07"))
        self.assertEqual(rate_for("CH"), Decimal("0.081"))

    def test_exempt_customer_pays_no_tax(self):
        self.assertEqual(rate_for("FR", customer(exempt=True)), Decimal("0"))
        self.assertEqual(rate_for("FR", customer()), Decimal("0.20"))

    def test_tax_for_plain_order(self):
        self.assertEqual(tax_for_order(order_with([("P-105", 1)])), Decimal("16.91"))

    def test_tax_is_rounded_half_up(self):
        order = order_with([("P-105", 1)], country="CH")
        self.assertEqual(tax_for_order(order), Decimal("7.21"))

    def test_tax_is_on_discounted_net(self):
        _customers, orders, _inv = load_demo()
        self.assertEqual(tax_for_order(orders[0]), Decimal("22.31"))

    def test_exempt_order_has_zero_tax(self):
        order = order_with([("P-105", 1)], exempt=True)
        self.assertEqual(tax_for_order(order), Decimal("0.00"))

    def test_breakdown_per_country(self):
        _customers, orders, _inv = load_demo()
        self.assertEqual(
            tax_breakdown(orders),
            {
                "DE": Decimal("25.62"),
                "FR": Decimal("13.73"),
                "US": Decimal("9.80"),
                "CZ": Decimal("13.10"),
                "SE": Decimal("18.20"),
            },
        )


class ShippingTests(unittest.TestCase):
    def test_home_country_flat_rate(self):
        self.assertEqual(shipping_cost(order_with([("P-103", 1)])), Decimal("6.50"))

    def test_international_surcharge(self):
        self.assertEqual(shipping_cost(order_with([("P-103", 1)], country="FR")), Decimal("14.50"))
        self.assertEqual(shipping_cost(order_with([("P-103", 1)], country="US")), Decimal("14.50"))

    def test_heavy_parcel_adds_per_kg_fee(self):
        order = order_with([("P-106", 2)])
        self.assertEqual(shipping_cost(order), Decimal("7.22"))

    def test_free_shipping_over_threshold(self):
        order = order_with([("P-105", 2)])
        self.assertTrue(is_free_shipping(order))
        self.assertEqual(shipping_cost(order), Decimal("0.00"))

    def test_threshold_is_inclusive(self):
        order = order_with([("P-101", 5), ("P-111", 7)])
        self.assertTrue(is_free_shipping(order))

    def test_just_below_threshold_pays(self):
        order = order_with([("P-101", 4), ("P-111", 7)])
        self.assertFalse(is_free_shipping(order))
        self.assertEqual(shipping_cost(order), Decimal("6.50"))

    def test_free_shipping_uses_discounted_amount(self):
        items = [("P-105", 1), ("P-103", 2)]
        self.assertEqual(shipping_cost(order_with(items)), Decimal("0.00"))
        self.assertEqual(shipping_cost(order_with(items, tier="gold")), Decimal("6.50"))

    def test_empty_order_ships_nothing(self):
        self.assertEqual(shipping_cost(order_with([])), Decimal("0.00"))


if __name__ == "__main__":
    unittest.main()
