import json
import unittest
from datetime import date

from helpers import eur, sample_journal
from ledger import Money, Transaction
from ledger.exporter import format_amount, journal_to_json, transactions_to_csv, trial_balance_to_csv


class FormatAmountTests(unittest.TestCase):
    def test_styles(self):
        value = Money("-1234.5")
        self.assertEqual(format_amount(value), "-1234.50")
        self.assertEqual(format_amount(value, "parens"), "(1234.50)")
        self.assertEqual(format_amount(value, "german"), "-1.234,50")
        self.assertEqual(format_amount(Money("1234567.891"), "german"), "1.234.567,89")
        self.assertEqual(format_amount(Money("5"), "parens"), "5.00")

    def test_currency_without_minor_units(self):
        self.assertEqual(format_amount(Money("1234", "JPY"), "german"), "1.234")

    def test_unknown_style(self):
        with self.assertRaises(ValueError):
            format_amount(Money("1"), "roman")


class CsvTests(unittest.TestCase):
    def test_transactions_to_csv(self):
        tx = Transaction.transfer("t1", date(2024, 1, 5), "Rent, January", "5000", "1000", eur("800.00"))
        self.assertEqual(
            transactions_to_csv([tx]),
            "id,date,description,account,amount,currency\n"
            't1,2024-01-05,"Rent, January",5000,800.00,EUR\n'
            't1,2024-01-05,"Rent, January",1000,-800.00,EUR\n',
        )

    def test_trial_balance_to_csv(self):
        lines = trial_balance_to_csv(sample_journal(), date(2024, 1, 31)).splitlines()
        self.assertEqual(lines[0], "code,name,debit,credit")
        self.assertIn("1000,Bank,5400.00,0.00", lines)
        self.assertIn("3000,Owner equity,0.00,5000.00", lines)


class JsonTests(unittest.TestCase):
    def test_journal_to_json(self):
        data = json.loads(journal_to_json(sample_journal()))
        self.assertEqual(data["base_currency"], "EUR")
        self.assertEqual(len(data["transactions"]), 7)
        self.assertEqual(data["transactions"][2]["postings"][0], {"account": "5000", "amount": "800.00", "currency": "EUR"})


if __name__ == "__main__":
    unittest.main()
