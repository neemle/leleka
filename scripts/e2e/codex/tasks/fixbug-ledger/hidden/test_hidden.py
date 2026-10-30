"""Extra cases for the bug classes behind the visible failures."""

import unittest
from datetime import date, timedelta
from decimal import Decimal

from ledger import Account, AccountKind, Chart, Journal, Money, Transaction, default_chart
from ledger.calendar import BusinessCalendar
from ledger.fx import RateTable
from ledger.importer import load_statement, parse_amount
from ledger.reports import monthly_totals
from ledger.rounding import round_decimal, round_half_even, round_to_increment

D = Decimal


def minor(parts):
    return [p.to_minor() for p in parts]


class AllocateNegative(unittest.TestCase):
    def test_one_cent_split_three_ways(self):
        self.assertEqual(minor(Money("-0.01").split(3)), [-1, 0, 0])
        self.assertEqual(minor(Money("0.01").split(3)), [1, 0, 0])

    def test_parts_add_up_for_many_amounts(self):
        for cents in list(range(-300, 301, 7)) + [-9999, 12345, -100001]:
            for ratios in ([2, 3, 5], [1, 1, 1], [7, 0, 3], [1, 2, 3, 4, 5, 6, 7]):
                parts = Money.from_minor(cents).allocate(ratios)
                self.assertEqual(sum(minor(parts)), cents, (cents, ratios))
                self.assertEqual(len(parts), len(ratios))

    def test_negative_mirrors_positive(self):
        for cents in (1, 7, 100, 1001, 99999):
            for ratios in ([3, 1, 6], [1, 1, 1], [5, 3, 2]):
                positive = minor(Money.from_minor(cents).allocate(ratios))
                negative = minor(Money.from_minor(-cents).allocate(ratios))
                self.assertEqual(negative, [-x for x in positive], (cents, ratios))

    def test_policy_for_negative_amounts(self):
        self.assertEqual(minor(Money("-0.07").allocate([3, 1, 6])), [-3, 0, -4])
        self.assertEqual(minor(Money("-0.01").allocate([0, 1, 1])), [0, -1, 0])

    def test_negative_without_minor_units(self):
        self.assertEqual(minor(Money("-100", "JPY").split(3)), [-34, -33, -33])
        self.assertEqual(minor(Money("-1.000", "KWD").split(3)), [-334, -333, -333])

    def test_positive_behaviour_is_unchanged(self):
        self.assertEqual(minor(Money("100.00").allocate([1, 1, 1])), [3334, 3333, 3333])
        self.assertEqual(minor(Money("0.05").allocate([3, 7])), [2, 3])
        self.assertEqual(minor(Money("0.00").split(4)), [0, 0, 0, 0])

    def test_refund_split_in_a_journal(self):
        journal = Journal(default_chart())
        tx = Transaction.from_split(
            "r1", date(2024, 5, 3), "Refund", "1000", {"5000": 2, "5100": 1, "5200": 1}, Money("-10.01"),
        )
        journal.post(tx)
        self.assertEqual(journal.balance("1000"), Money("10.01"))
        self.assertEqual(sum(journal.balance(c).amount for c in ("5000", "5100", "5200")), D("-10.01"))


class RoundingTies(unittest.TestCase):
    def test_tie_table(self):
        expected = {
            "0.005": "0.00", "0.015": "0.02", "0.025": "0.02", "0.065": "0.06", "0.075": "0.08",
            "0.155": "0.16", "0.175": "0.18", "0.235": "0.24", "1.005": "1.00", "2.675": "2.68",
            "-0.015": "-0.02", "-0.025": "-0.02", "-2.675": "-2.68", "10.125": "10.12", "10.135": "10.14",
        }
        for text, want in expected.items():
            self.assertEqual(str(round_half_even(D(text))), want, text)

    def test_other_places(self):
        self.assertEqual(str(round_half_even(D("1.0005"), 3)), "1.000")
        self.assertEqual(str(round_half_even(D("1.0015"), 3)), "1.002")
        self.assertEqual(str(round_half_even(D("0.5"), 0)), "0")
        self.assertEqual(str(round_half_even(D("1.5"), 0)), "2")
        self.assertEqual(str(round_half_even(D("2.5"), 0)), "2")

    def test_large_values_keep_every_digit(self):
        self.assertEqual(str(round_half_even(D("12345678901234567.125"))), "12345678901234567.12")
        self.assertEqual(str(round_half_even(D("12345678901234567.135"))), "12345678901234567.14")

    def test_not_quite_ties(self):
        self.assertEqual(str(round_half_even(D("0.1250000000000000000001"))), "0.13")
        self.assertEqual(str(round_half_even(D("0.1249999999999999999999"))), "0.12")

    def test_round_decimal_default_mode(self):
        self.assertEqual(round_decimal(D("0.025")), D("0.02"))
        self.assertEqual(round_decimal(D("0.025"), 2, "half_up"), D("0.03"))

    def test_increment_ties(self):
        step = D("0.05")
        self.assertEqual(round_to_increment(D("1.025"), step), D("1.00"))
        self.assertEqual(round_to_increment(D("1.075"), step), D("1.10"))

    def test_money_and_fx_use_the_same_rounding(self):
        self.assertEqual(Money("1.50") * D("1.07"), Money("1.60"))
        self.assertEqual(Money("10.00") * D("0.0025"), Money("0.02"))
        self.assertEqual(Money("10.00") * D("0.0075"), Money("0.08"))
        table = RateTable("EUR")
        table.set_rate("USD", "1.07", date(2024, 1, 1))
        day = date(2024, 2, 1)
        self.assertEqual(table.convert(Money("2.50"), "USD", day), Money("2.68", "USD"))
        self.assertEqual(table.convert(Money("0.50"), "USD", day), Money("0.54", "USD"))
        self.assertEqual(table.convert(Money("1.50"), "USD", day), Money("1.60", "USD"))


class AccountLabelState(unittest.TestCase):
    def test_default_labels_are_not_shared(self):
        accounts = [Account(str(i), "A%d" % i, AccountKind.ASSET) for i in range(4)]
        accounts[0].add_label("x")
        accounts[2].add_label("y")
        self.assertEqual([a.labels for a in accounts], [["x"], [], ["y"], []])
        self.assertIsNot(accounts[1].labels, accounts[3].labels)

    def test_labels_argument_is_copied(self):
        source = ["cash"]
        account = Account("1", "Bank", AccountKind.ASSET, source)
        account.add_label("main")
        self.assertEqual(source, ["cash"])
        self.assertEqual(account.labels, ["cash", "main"])

    def test_labels_none_and_tuple(self):
        self.assertEqual(Account("1", "A", AccountKind.ASSET, None).labels, [])
        account = Account("2", "B", AccountKind.ASSET, ("p", "q"))
        account.add_label("r")
        self.assertEqual(account.labels, ["p", "q", "r"])

    def test_default_chart_accounts_are_independent(self):
        chart = default_chart()
        chart.get("1000").add_label("liquid")
        self.assertEqual([a.code for a in chart.by_label("liquid")], ["1000"])
        self.assertEqual(default_chart().by_label("liquid"), [])
        fresh = Chart([Account("9", "Z", AccountKind.EQUITY)])
        self.assertEqual(fresh.by_label("liquid"), [])


class BusinessDayStarts(unittest.TestCase):
    def setUp(self):
        self.cal = BusinessCalendar.for_years([2024, 2025])

    def test_forward_from_weekend(self):
        saturday, sunday = date(2024, 3, 2), date(2024, 3, 3)
        self.assertEqual(self.cal.add_business_days(saturday, 1), date(2024, 3, 4))
        self.assertEqual(self.cal.add_business_days(sunday, 1), date(2024, 3, 4))
        self.assertEqual(self.cal.add_business_days(saturday, 5), date(2024, 3, 8))
        self.assertEqual(self.cal.add_business_days(sunday, 6), date(2024, 3, 11))

    def test_zero_returns_the_start(self):
        for d in (date(2024, 3, 2), date(2024, 3, 3), date(2024, 5, 1), date(2024, 3, 6)):
            self.assertEqual(self.cal.add_business_days(d, 0), d)

    def test_backward_from_weekend(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 2), -1), date(2024, 3, 1))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 3), -1), date(2024, 3, 1))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 3), -2), date(2024, 2, 29))

    def test_from_holidays(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 12, 25), 1), date(2024, 12, 27))
        self.assertEqual(self.cal.add_business_days(date(2024, 12, 26), 1), date(2024, 12, 27))
        self.assertEqual(self.cal.add_business_days(date(2024, 12, 25), -1), date(2024, 12, 24))
        self.assertEqual(self.cal.add_business_days(date(2025, 1, 1), 1), date(2025, 1, 2))

    def test_custom_holiday_on_monday(self):
        cal = BusinessCalendar([date(2024, 4, 1)])
        self.assertEqual(cal.add_business_days(date(2024, 3, 30), 1), date(2024, 4, 2))
        self.assertEqual(cal.add_business_days(date(2024, 3, 29), 1), date(2024, 4, 2))
        self.assertEqual(cal.add_business_days(date(2024, 4, 1), 1), date(2024, 4, 2))

    def test_distance_and_addition_agree(self):
        start = date(2024, 11, 20)
        for offset in range(0, 70):
            first = start + timedelta(days=offset)
            for n in range(1, 9):
                result = self.cal.add_business_days(first, n)
                self.assertTrue(self.cal.is_business_day(result), (first, n))
                self.assertEqual(self.cal.business_days_between(first, result), n, (first, n))

    def test_business_day_arithmetic_is_consistent_for_business_starts(self):
        start = self.cal.next_business_day(date(2024, 11, 20))
        for n in range(-10, 11):
            there = self.cal.add_business_days(start, n)
            self.assertEqual(self.cal.add_business_days(there, -n), start, n)


class MonthlyReportYears(unittest.TestCase):
    def build(self, rows):
        journal = Journal(default_chart())
        for number, (day, amount) in enumerate(rows):
            journal.post(Transaction.transfer("m%d" % number, day, "x", "1000", "4000", Money(amount)))
        return journal

    def test_three_years_of_march(self):
        journal = self.build([(date(2022, 3, 4), "10"), (date(2023, 3, 5), "20"), (date(2024, 3, 6), "30")])
        totals = monthly_totals(journal, "1000")
        self.assertEqual(
            list(totals.items()),
            [(date(2022, 3, 1), Money("10")), (date(2023, 3, 1), Money("20")), (date(2024, 3, 1), Money("30"))],
        )

    def test_posted_out_of_order(self):
        journal = self.build([(date(2024, 1, 9), "5"), (date(2023, 1, 9), "7"), (date(2023, 6, 1), "11"), (date(2024, 6, 2), "13")])
        totals = monthly_totals(journal, "1000")
        self.assertEqual(list(totals), [date(2023, 1, 1), date(2023, 6, 1), date(2024, 1, 1), date(2024, 6, 1)])
        self.assertEqual(totals[date(2024, 6, 1)], Money("13"))

    def test_range_filter_across_years(self):
        journal = self.build([(date(2022, 2, 1), "1"), (date(2023, 2, 1), "2"), (date(2024, 2, 1), "4"), (date(2024, 2, 20), "8")])
        totals = monthly_totals(journal, "1000", date(2023, 1, 1), date(2024, 12, 31))
        self.assertEqual(totals, {date(2023, 2, 1): Money("2"), date(2024, 2, 1): Money("12")})

    def test_single_year_behaviour_is_unchanged(self):
        journal = self.build([(date(2024, 1, 31), "1"), (date(2024, 2, 1), "2"), (date(2024, 2, 29), "3")])
        totals = monthly_totals(journal, "1000")
        self.assertEqual(totals, {date(2024, 1, 1): Money("1"), date(2024, 2, 1): Money("5")})


class SeparatorHandling(unittest.TestCase):
    def test_commas_that_group_thousands(self):
        cases = {
            "1,234": "1234", "12,345": "12345", "123,456": "123456", "1,234,567": "1234567",
            "(1,234)": "-1234", "-1,234": "-1234", "\u20ac1,234": "1234", "1,234-": "-1234",
        }
        for text, want in cases.items():
            self.assertEqual(parse_amount(text), D(want), text)

    def test_commas_that_are_decimal_marks(self):
        cases = {"1,5": "1.5", "12,34": "12.34", "0,125": "0.125", "1,2345": "1.2345", "1234,567": "1234.567", "-0,99": "-0.99"}
        for text, want in cases.items():
            self.assertEqual(parse_amount(text), D(want), text)

    def test_mixed_notation_still_works(self):
        cases = {
            "1,234.5": "1234.5", "1.234,5": "1234.5", "12.345.678,9": "12345678.9", "(1.234,50)": "-1234.50",
            "1 234 567,89": "1234567.89", "12.5": "12.5", "1.234": "1234", "100": "100",
        }
        for text, want in cases.items():
            self.assertEqual(parse_amount(text), D(want), text)

    def test_statement_with_quoted_thousands(self):
        text = 'date,description,amount\n2024-03-01,Bonus,"2,500"\n2024-03-02,Fee,"(1,250)"\n'
        first, second = load_statement(text)
        self.assertEqual(first.postings[0].amount, Money("2500"))
        self.assertEqual(second.postings[0].amount, Money("-1250"))

    def test_invalid_amounts_still_rejected(self):
        for text in ("", "()", "1,2,3x", "-", "abc", "1e3"):
            with self.assertRaises(ValueError, msg=text):
                parse_amount(text)


if __name__ == "__main__":
    unittest.main()
