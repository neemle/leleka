import unittest
from datetime import date

from helpers import eur, sample_journal
from ledger import Journal, Money, Transaction, default_chart
from ledger.accounts import UnknownAccount
from ledger.journal import DuplicateTransaction
from ledger.transactions import Posting, UnbalancedTransaction


class PostingTests(unittest.TestCase):
    def test_post_and_count(self):
        self.assertEqual(len(sample_journal()), 7)

    def test_duplicate_id_is_rejected(self):
        journal = sample_journal()
        again = Transaction.transfer("t1", date(2024, 4, 1), "dup", "1000", "3000", eur("1.00"))
        with self.assertRaises(DuplicateTransaction):
            journal.post(again)
        self.assertEqual(len(journal), 7)

    def test_unknown_account_is_rejected(self):
        journal = Journal(default_chart())
        tx = Transaction.transfer("x", date(2024, 1, 1), "bad", "1000", "9999", eur("1.00"))
        with self.assertRaises(UnknownAccount):
            journal.post(tx)
        self.assertEqual(len(journal), 0)

    def test_unbalanced_is_rejected(self):
        journal = Journal(default_chart())
        tx = Transaction("x", date(2024, 1, 1), "bad", [Posting("1000", eur("2")), Posting("3000", eur("-1"))])
        with self.assertRaises(UnbalancedTransaction):
            journal.post(tx)


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.journal = sample_journal()

    def test_transactions_are_ordered(self):
        ids = [tx.id for tx in self.journal.transactions()]
        self.assertEqual(ids, ["t1", "t2", "t3", "t4", "t5", "t6", "t7"])

    def test_date_filter_is_inclusive(self):
        found = self.journal.transactions(date(2024, 1, 10), date(2024, 2, 3))
        self.assertEqual([tx.id for tx in found], ["t2", "t3", "t4"])

    def test_account_filter(self):
        found = self.journal.transactions(account="4000")
        self.assertEqual([tx.id for tx in found], ["t2", "t5"])

    def test_balance_as_of_is_inclusive(self):
        self.assertEqual(self.journal.balance("1000"), eur("5253.35"))
        self.assertEqual(self.journal.balance("1000", date(2024, 1, 15)), eur("5400.00"))
        self.assertEqual(self.journal.balance("1000", date(2024, 1, 14)), eur("6200.00"))

    def test_balance_in_other_currency_is_zero(self):
        self.assertEqual(self.journal.balance("1000", currency="USD"), Money.zero("USD"))

    def test_natural_balance_flips_credit_accounts(self):
        self.assertEqual(self.journal.balance("4000"), eur("-2100.00"))
        self.assertEqual(self.journal.natural_balance("4000"), eur("2100.00"))
        self.assertEqual(self.journal.natural_balance("5000"), eur("1600.00"))

    def test_movement_in_period(self):
        self.assertEqual(self.journal.movement("1000", date(2024, 2, 1), date(2024, 2, 29)), eur("653.35"))

    def test_trial_balance_sums_to_zero(self):
        trial = self.journal.trial_balance()
        self.assertEqual(sorted(trial), ["1000", "3000", "4000", "5000", "5100", "5200"])
        self.assertEqual(sum((v.amount for v in trial.values())), 0)

    def test_statement_has_running_balance(self):
        lines = self.journal.statement("1000")
        self.assertEqual([line.tx_id for line in lines], ["t1", "t2", "t3", "t4", "t5", "t6", "t7"])
        self.assertEqual(lines[2].amount, eur("-800.00"))
        self.assertEqual(lines[2].balance, eur("5400.00"))
        self.assertEqual(lines[-1].balance, eur("5253.35"))


if __name__ == "__main__":
    unittest.main()
