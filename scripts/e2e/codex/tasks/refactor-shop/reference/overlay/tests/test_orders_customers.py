import unittest
from datetime import date

from helpers import customer, order_with
from shop.customers import (
    Customer,
    customers_by_tier,
    find_customer,
    is_valid_email,
    load_customers,
    suggest_tier,
    years_as_customer,
)
from shop.orders import add_line, new_order, order_summary, order_weight, remove_line
from shop.products import find_products, get_product, price_of, search_products
from shop.sample import CUSTOMERS_CSV, load_demo
from decimal import Decimal


class CustomerTests(unittest.TestCase):
    def test_load_customers(self):
        customers = load_customers(CUSTOMERS_CSV)
        self.assertEqual(len(customers), 6)
        first = customers[0]
        self.assertIsInstance(first, Customer)
        self.assertEqual((first.cid, first.name, first.tier, first.country), ("c001", "Anna Becker", "gold", "DE"))
        self.assertEqual(first.joined, date(2019, 3, 14))
        self.assertFalse(first.tax_exempt)

    def test_exempt_flag(self):
        customers = load_customers(CUSTOMERS_CSV)
        self.assertEqual([c.cid for c in customers if c.tax_exempt], ["c005"])

    def test_blank_lines_and_comments_are_skipped(self):
        text = "\n# comment\n\nc9, Zed, z@example.org, , AT, 2022-12-31, 0\n"
        customers = load_customers(text)
        self.assertEqual(len(customers), 1)
        self.assertEqual(customers[0].tier, "bronze")

    def test_bad_join_date_is_rejected(self):
        with self.assertRaises(ValueError):
            load_customers("c9, Zed, z@example.org, gold, AT, 2022-13-40, 0")

    def test_find_customer(self):
        customers = load_customers(CUSTOMERS_CSV)
        self.assertEqual(find_customer(customers, "c004").name, "Mira Novak")
        self.assertIsNone(find_customer(customers, "c999"))

    def test_group_by_tier(self):
        groups = customers_by_tier(load_customers(CUSTOMERS_CSV))
        self.assertEqual(sorted(groups), ["bronze", "gold", "platinum", "silver"])
        self.assertEqual(len(groups["silver"]), 2)

    def test_years_as_customer(self):
        c = Customer("c1", "A", "a@example.org", joined=date(2020, 6, 15))
        self.assertEqual(years_as_customer(c, date(2024, 6, 14)), 3)
        self.assertEqual(years_as_customer(c, date(2024, 6, 15)), 4)
        self.assertEqual(years_as_customer(Customer("c2", "B", "b@example.org"), date(2024, 1, 1)), 0)

    def test_email_validation(self):
        self.assertTrue(is_valid_email("a@example.org"))
        self.assertFalse(is_valid_email("a@@example.org"))
        self.assertFalse(is_valid_email("@example.org"))
        self.assertFalse(is_valid_email("a@example."))

    def test_suggest_tier(self):
        self.assertEqual(suggest_tier(Decimal("499.99")), "bronze")
        self.assertEqual(suggest_tier(Decimal("500")), "silver")
        self.assertEqual(suggest_tier(Decimal("2500")), "gold")
        self.assertEqual(suggest_tier(Decimal("9000")), "platinum")


class ProductTests(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(get_product("P-105").name, "Mechanical keyboard")
        self.assertEqual(price_of("P-100"), Decimal("4.50"))
        with self.assertRaises(KeyError):
            get_product("P-999")

    def test_find_by_category_skips_inactive(self):
        self.assertEqual([p.sku for p in find_products("office")], ["P-110"])
        self.assertEqual(len(find_products("electronics")), 3)

    def test_search(self):
        self.assertEqual([p.sku for p in search_products("PENS")], ["P-101"])
        self.assertEqual(search_products("fax"), [])


class OrderTests(unittest.TestCase):
    def test_country_defaults_to_customer_country(self):
        order = new_order("T-9", customer(country="FR"))
        self.assertEqual(order.ship_country, "FR")
        self.assertEqual(order.lines, [])

    def test_adding_same_sku_merges_lines(self):
        order = order_with([("P-100", 2)])
        add_line(order, get_product("P-100"), 3)
        self.assertEqual(len(order.lines), 1)
        self.assertEqual(order.lines[0].qty, 5)

    def test_quantity_must_be_positive(self):
        order = order_with([])
        with self.assertRaises(ValueError):
            add_line(order, get_product("P-100"), 0)

    def test_remove_line(self):
        order = order_with([("P-100", 2), ("P-101", 1)])
        self.assertTrue(remove_line(order, "P-100"))
        self.assertFalse(remove_line(order, "P-100"))
        self.assertEqual([l.product.sku for l in order.lines], ["P-101"])

    def test_weight(self):
        order = order_with([("P-106", 2), ("P-100", 1)])
        self.assertEqual(order_weight(order), Decimal("5.90"))

    def test_summary_text(self):
        _customers, orders, _inv = load_demo()
        self.assertEqual(order_summary(orders[0]), "Order O-1001: 2 lines, total 139.74 EUR")
        self.assertEqual(order_summary(orders[6]), "Order O-1007: 1 lines, total 27.25 EUR")


if __name__ == "__main__":
    unittest.main()
