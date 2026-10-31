"""Shared fixtures for the ledger tests."""

from datetime import date

from ledger import Journal, Money, Transaction, default_chart


def eur(text):
    return Money(text, "EUR")


def sample_journal():
    """Three months of activity in 2024; the bank balance ends at 5253.35."""
    journal = Journal(default_chart())
    journal.post_all([
        Transaction.transfer("t1", date(2024, 1, 5), "Opening deposit", "1000", "3000", eur("5000.00")),
        Transaction.transfer("t2", date(2024, 1, 10), "Consulting invoice", "1000", "4000", eur("1200.00")),
        Transaction.transfer("t3", date(2024, 1, 15), "January rent", "5000", "1000", eur("800.00")),
        Transaction.transfer("t4", date(2024, 2, 3), "Groceries", "5100", "1000", eur("150.25")),
        Transaction.transfer("t5", date(2024, 2, 20), "Consulting invoice", "1000", "4000", eur("900.00")),
        Transaction.transfer("t6", date(2024, 2, 28), "Electricity", "5200", "1000", eur("96.40")),
        Transaction.transfer("t7", date(2024, 3, 1), "March rent", "5000", "1000", eur("800.00")),
    ])
    return journal


def two_year_journal():
    """Activity in January 2023 and January 2024 plus December 2023."""
    journal = Journal(default_chart())
    journal.post_all([
        Transaction.transfer("a1", date(2023, 1, 9), "Salary", "1000", "4000", eur("2000.00")),
        Transaction.transfer("a2", date(2023, 12, 20), "Salary", "1000", "4000", eur("2100.00")),
        Transaction.transfer("a3", date(2024, 1, 8), "Salary", "1000", "4000", eur("2200.00")),
        Transaction.transfer("a4", date(2024, 1, 20), "Rent", "5000", "1000", eur("700.00")),
    ])
    return journal
