import unittest

from ledger.accounts import Account, AccountKind, Chart, DuplicateAccount, UnknownAccount, default_chart


class AccountKindTests(unittest.TestCase):
    def test_normal_sides(self):
        self.assertEqual(AccountKind.ASSET.normal_side, "debit")
        self.assertEqual(AccountKind.EXPENSE.normal_side, "debit")
        self.assertEqual(AccountKind.LIABILITY.normal_side, "credit")
        self.assertEqual(AccountKind.EQUITY.normal_side, "credit")
        self.assertEqual(AccountKind.INCOME.normal_side, "credit")


class AccountTests(unittest.TestCase):
    def test_labels_from_iterable(self):
        account = Account("1000", "Bank", AccountKind.ASSET, ["cash", "main"])
        self.assertEqual(account.labels, ["cash", "main"])
        self.assertTrue(account.has_label("main"))

    def test_add_label_ignores_duplicates(self):
        account = Account("1000", "Bank", AccountKind.ASSET)
        account.add_label("cash")
        account.add_label("cash")
        self.assertEqual(account.labels, ["cash"])
        self.assertTrue(account.has_label("cash"))

    def test_labels_belong_to_one_account(self):
        first = Account("1000", "Bank", AccountKind.ASSET)
        second = Account("1100", "Receivables", AccountKind.ASSET)
        first.add_label("liquid")
        self.assertEqual(second.labels, [])
        self.assertFalse(second.has_label("liquid"))


class ChartTests(unittest.TestCase):
    def setUp(self):
        self.chart = Chart([
            Account("2000", "Payables", AccountKind.LIABILITY),
            Account("1000", "Bank", AccountKind.ASSET),
            Account("1100", "Receivables", AccountKind.ASSET),
        ])

    def test_iteration_is_sorted_by_code(self):
        self.assertEqual([a.code for a in self.chart], ["1000", "1100", "2000"])

    def test_get_unknown_and_duplicate(self):
        self.assertEqual(self.chart.get("1000").name, "Bank")
        with self.assertRaises(UnknownAccount):
            self.chart.get("9999")
        with self.assertRaises(DuplicateAccount):
            self.chart.add(Account("1000", "Other", AccountKind.ASSET))

    def test_by_kind(self):
        self.assertEqual([a.code for a in self.chart.by_kind(AccountKind.ASSET)], ["1000", "1100"])

    def test_by_label_only_returns_labelled_accounts(self):
        self.chart.get("1100").add_label("trade")
        self.assertEqual([a.code for a in self.chart.by_label("trade")], ["1100"])

    def test_default_chart(self):
        chart = default_chart()
        self.assertIn("1000", chart)
        self.assertEqual(len(chart), 11)
        self.assertEqual(chart.get("5000").kind, AccountKind.EXPENSE)


if __name__ == "__main__":
    unittest.main()
