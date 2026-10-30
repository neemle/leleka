import unittest
from datetime import date
from decimal import Decimal

from ledger.fx import MissingRate, RateTable
from ledger.money import Money

DAY = date(2024, 3, 15)


class RateTests(unittest.TestCase):
    def setUp(self):
        self.table = RateTable("EUR")
        self.table.set_rate("USD", "1.10", date(2024, 1, 1))
        self.table.set_rate("USD", "1.20", date(2024, 3, 1))
        self.table.set_rate("GBP", "0.85", date(2024, 1, 1))

    def test_base_rate_is_one(self):
        self.assertEqual(self.table.rate("EUR", DAY), Decimal(1))

    def test_latest_rate_on_or_before_date(self):
        self.assertEqual(self.table.rate("USD", date(2024, 2, 29)), Decimal("1.10"))
        self.assertEqual(self.table.rate("USD", date(2024, 3, 1)), Decimal("1.20"))
        self.assertEqual(self.table.rate("usd", DAY), Decimal("1.20"))

    def test_missing_rates(self):
        with self.assertRaises(MissingRate):
            self.table.rate("CHF", DAY)
        with self.assertRaises(MissingRate):
            self.table.rate("USD", date(2023, 12, 31))

    def test_invalid_rates(self):
        with self.assertRaises(ValueError):
            self.table.set_rate("EUR", "1", DAY)
        with self.assertRaises(ValueError):
            self.table.set_rate("CHF", "0", DAY)

    def test_setting_a_rate_twice_replaces_it(self):
        self.table.set_rate("USD", "1.25", date(2024, 3, 1))
        self.assertEqual(self.table.rate("USD", DAY), Decimal("1.25"))


class ConvertTests(unittest.TestCase):
    def setUp(self):
        self.table = RateTable("EUR")
        self.table.set_rate("USD", "1.10", date(2024, 1, 1))
        self.table.set_rate("GBP", "0.80", date(2024, 1, 1))
        self.table.set_rate("JPY", "160.45", date(2024, 1, 1))

    def test_from_base(self):
        self.assertEqual(self.table.convert(Money("100.00", "EUR"), "USD", DAY), Money("110.00", "USD"))

    def test_to_base(self):
        self.assertEqual(self.table.convert(Money("110.00", "USD"), "EUR", DAY), Money("100.00", "EUR"))

    def test_between_two_foreign_currencies(self):
        self.assertEqual(self.table.convert(Money("55.00", "USD"), "GBP", DAY), Money("40.00", "GBP"))
        self.assertEqual(self.table.cross_rate("USD", "GBP", DAY).quantize(Decimal("0.0001")), Decimal("0.7273"))

    def test_same_currency_is_unchanged(self):
        money = Money("12.34", "USD")
        self.assertIs(self.table.convert(money, "usd", DAY), money)

    def test_target_without_minor_units(self):
        self.assertEqual(self.table.convert(Money("10.00", "EUR"), "JPY", DAY), Money("1604", "JPY"))

    def test_ties_round_half_even(self):
        self.table.set_rate("CHF", "1.07", date(2024, 1, 1))
        self.assertEqual(self.table.convert(Money("2.50", "EUR"), "CHF", DAY), Money("2.68", "CHF"))
        self.assertEqual(self.table.convert(Money("1.50", "EUR"), "CHF", DAY), Money("1.60", "CHF"))


if __name__ == "__main__":
    unittest.main()
