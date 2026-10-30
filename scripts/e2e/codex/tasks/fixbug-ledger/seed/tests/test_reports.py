import unittest
from datetime import date

from helpers import eur, sample_journal, two_year_journal
from ledger import reports


class MonthlyTotalsTests(unittest.TestCase):
    def test_bank_by_month(self):
        totals = reports.monthly_totals(sample_journal(), "1000")
        self.assertEqual(list(totals), [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)])
        self.assertEqual(totals[date(2024, 1, 1)], eur("5400.00"))
        self.assertEqual(totals[date(2024, 2, 1)], eur("653.35"))
        self.assertEqual(totals[date(2024, 3, 1)], eur("-800.00"))

    def test_period_limits(self):
        totals = reports.monthly_totals(sample_journal(), "1000", date(2024, 2, 1), date(2024, 2, 29))
        self.assertEqual(list(totals), [date(2024, 2, 1)])

    def test_income_account_is_negative(self):
        totals = reports.monthly_totals(sample_journal(), "4000")
        self.assertEqual(totals[date(2024, 1, 1)], eur("-1200.00"))

    def test_same_month_in_different_years_is_not_merged(self):
        totals = reports.monthly_totals(two_year_journal(), "1000")
        self.assertEqual(list(totals), [date(2023, 1, 1), date(2023, 12, 1), date(2024, 1, 1)])
        self.assertEqual(totals[date(2023, 1, 1)], eur("2000.00"))
        self.assertEqual(totals[date(2024, 1, 1)], eur("1500.00"))

    def test_year_boundary_months_stay_separate(self):
        totals = reports.monthly_totals(two_year_journal(), "4000", date(2023, 12, 1), date(2024, 1, 31))
        self.assertEqual(totals[date(2023, 12, 1)], eur("-2100.00"))
        self.assertEqual(totals[date(2024, 1, 1)], eur("-2200.00"))


class StatementReportTests(unittest.TestCase):
    def test_income_statement(self):
        result = reports.income_statement(sample_journal(), date(2024, 1, 1), date(2024, 3, 31))
        self.assertEqual(result.income, eur("2100.00"))
        self.assertEqual(result.expenses, eur("1846.65"))
        self.assertEqual(result.net, eur("253.35"))
        self.assertEqual(result.by_account["5000"], eur("1600.00"))

    def test_income_statement_for_one_month(self):
        result = reports.income_statement(sample_journal(), date(2024, 2, 1), date(2024, 2, 29))
        self.assertEqual(result.income, eur("900.00"))
        self.assertEqual(sorted(result.by_account), ["4000", "5100", "5200"])

    def test_balance_sheet_balances(self):
        sheet = reports.balance_sheet(sample_journal(), date(2024, 3, 31))
        self.assertEqual(sheet["assets"], eur("5253.35"))
        self.assertEqual(sheet["liabilities"], eur("0.00"))
        self.assertEqual(sheet["equity"], eur("5253.35"))
        self.assertEqual(sheet["assets"], sheet["liabilities"] + sheet["equity"])

    def test_trial_balance_rows(self):
        rows = reports.trial_balance_rows(sample_journal(), date(2024, 1, 31))
        by_code = {code: (debit, credit) for code, _name, debit, credit in rows}
        self.assertEqual(by_code["1000"], (eur("5400.00"), eur("0")))
        self.assertEqual(by_code["3000"], (eur("0"), eur("5000.00")))

    def test_top_expenses(self):
        top = reports.top_expenses(sample_journal(), date(2024, 1, 1), date(2024, 3, 31), limit=2)
        self.assertEqual(top, [("5000", eur("1600.00")), ("5100", eur("150.25"))])


if __name__ == "__main__":
    unittest.main()
