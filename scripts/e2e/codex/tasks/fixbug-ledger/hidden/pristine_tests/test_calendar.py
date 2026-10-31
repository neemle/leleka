import unittest
from datetime import date

from ledger.calendar import BusinessCalendar, fixed_holidays

# 2024-03-01 is a Friday, 2024-05-01 (Labour Day) a Wednesday, 2024-12-25 a Wednesday.


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.cal = BusinessCalendar.for_years([2024])

    def test_fixed_holidays(self):
        self.assertEqual(
            sorted(fixed_holidays(2024)),
            [date(2024, 1, 1), date(2024, 5, 1), date(2024, 12, 25), date(2024, 12, 26)],
        )

    def test_is_business_day(self):
        self.assertTrue(self.cal.is_business_day(date(2024, 3, 1)))
        self.assertFalse(self.cal.is_business_day(date(2024, 3, 2)))
        self.assertFalse(self.cal.is_business_day(date(2024, 3, 3)))
        self.assertFalse(self.cal.is_business_day(date(2024, 5, 1)))

    def test_custom_weekend(self):
        cal = BusinessCalendar(weekend=(4, 5))
        self.assertFalse(cal.is_business_day(date(2024, 3, 1)))
        self.assertTrue(cal.is_business_day(date(2024, 3, 3)))

    def test_next_and_previous_business_day(self):
        self.assertEqual(self.cal.next_business_day(date(2024, 3, 1)), date(2024, 3, 1))
        self.assertEqual(self.cal.next_business_day(date(2024, 3, 2)), date(2024, 3, 4))
        self.assertEqual(self.cal.next_business_day(date(2024, 12, 25)), date(2024, 12, 27))
        self.assertEqual(self.cal.previous_business_day(date(2024, 3, 3)), date(2024, 3, 1))

    def test_add_business_days_from_a_business_day(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 1), 1), date(2024, 3, 4))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 4), 5), date(2024, 3, 11))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 4), -1), date(2024, 3, 1))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 4), 0), date(2024, 3, 4))

    def test_add_business_days_skips_holidays(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 4, 30), 1), date(2024, 5, 2))
        self.assertEqual(self.cal.add_business_days(date(2024, 12, 24), 2), date(2024, 12, 30))

    def test_add_business_days_from_a_saturday(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 2), 1), date(2024, 3, 4))
        self.assertEqual(self.cal.add_business_days(date(2024, 3, 2), 3), date(2024, 3, 6))

    def test_add_business_days_from_a_holiday(self):
        self.assertEqual(self.cal.add_business_days(date(2024, 5, 1), 1), date(2024, 5, 2))

    def test_business_days_between(self):
        self.assertEqual(self.cal.business_days_between(date(2024, 3, 1), date(2024, 3, 4)), 1)
        self.assertEqual(self.cal.business_days_between(date(2024, 3, 4), date(2024, 3, 8)), 4)
        self.assertEqual(self.cal.business_days_between(date(2024, 3, 4), date(2024, 3, 4)), 0)
        self.assertEqual(self.cal.business_days_between(date(2024, 3, 8), date(2024, 3, 4)), -4)
        self.assertEqual(self.cal.business_days_between(date(2024, 4, 30), date(2024, 5, 3)), 2)

    def test_business_days_in_month(self):
        self.assertEqual(self.cal.business_days_in_month(2024, 3), 21)
        self.assertEqual(self.cal.business_days_in_month(2024, 5), 22)
        self.assertEqual(self.cal.business_days_in_month(2024, 12), 20)


if __name__ == "__main__":
    unittest.main()
