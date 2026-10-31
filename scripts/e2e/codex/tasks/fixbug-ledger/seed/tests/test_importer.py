import unittest
from datetime import date
from decimal import Decimal

from ledger import importer
from ledger.importer import ImportFormatError, parse_amount, parse_date

STATEMENT = """date,description,amount,category
2024-01-05,Opening deposit,"5,000.00",3000
2024-01-10,Consulting invoice,1200.00,4000

2024-01-15,January rent,-800.00,5000
2024-01-16,Coffee,-3.50,
"""

GERMAN = """Date;Description;Amount
15.03.2024;Miete;-1.234,50
16.03.2024;Gehalt;2.500,00
"""


class ParseAmountTests(unittest.TestCase):
    def test_plain_numbers(self):
        self.assertEqual(parse_amount("12"), Decimal("12"))
        self.assertEqual(parse_amount("12.50"), Decimal("12.50"))
        self.assertEqual(parse_amount("  7.05 "), Decimal("7.05"))

    def test_signs(self):
        self.assertEqual(parse_amount("-12.50"), Decimal("-12.50"))
        self.assertEqual(parse_amount("+12.50"), Decimal("12.50"))
        self.assertEqual(parse_amount("12.50-"), Decimal("-12.50"))

    def test_parenthesised_negatives(self):
        self.assertEqual(parse_amount("(1,234.50)"), Decimal("-1234.50"))
        self.assertEqual(parse_amount("( 12.00 )"), Decimal("-12.00"))
        self.assertEqual(parse_amount("($99.99)"), Decimal("-99.99"))

    def test_currency_marks_and_spaces(self):
        self.assertEqual(parse_amount("$1,234.50"), Decimal("1234.50"))
        self.assertEqual(parse_amount("\u20ac 12,50"), Decimal("12.50"))
        self.assertEqual(parse_amount("1 234,50"), Decimal("1234.50"))
        self.assertEqual(parse_amount("1\u00a0234,50"), Decimal("1234.50"))

    def test_both_separators(self):
        self.assertEqual(parse_amount("1,234.50"), Decimal("1234.50"))
        self.assertEqual(parse_amount("1.234,50"), Decimal("1234.50"))
        self.assertEqual(parse_amount("1,234,567.89"), Decimal("1234567.89"))
        self.assertEqual(parse_amount("1.234.567,89"), Decimal("1234567.89"))

    def test_decimal_comma(self):
        self.assertEqual(parse_amount("12,5"), Decimal("12.5"))
        self.assertEqual(parse_amount("0,75"), Decimal("0.75"))
        self.assertEqual(parse_amount("-1234,5"), Decimal("-1234.5"))

    def test_dot_as_thousands_separator(self):
        self.assertEqual(parse_amount("1.234"), Decimal("1234"))
        self.assertEqual(parse_amount("1.234.567"), Decimal("1234567"))
        self.assertEqual(parse_amount("0.125"), Decimal("0.125"))

    def test_comma_as_thousands_separator(self):
        self.assertEqual(parse_amount("1,234"), Decimal("1234"))
        self.assertEqual(parse_amount("(12,345)"), Decimal("-12345"))

    def test_rejects_garbage(self):
        for text in ("", "abc", "1e5", "--5", "1.2x", "NaN", "(5"):
            with self.assertRaises(ValueError, msg=text):
                parse_amount(text)


class ParseDateTests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(parse_date("2024-03-15"), date(2024, 3, 15))
        self.assertEqual(parse_date("15.03.2024"), date(2024, 3, 15))
        self.assertEqual(parse_date("03/15/2024"), date(2024, 3, 15))

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            parse_date("March 15th")


class ReadRowsTests(unittest.TestCase):
    def test_reads_rows_and_skips_blank_lines(self):
        rows = importer.read_rows(STATEMENT)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0].description, "Opening deposit")
        self.assertEqual(rows[0].amount, Decimal("5000.00"))
        self.assertEqual(rows[3].category, "")
        self.assertEqual(rows[3].line, 6)

    def test_german_file(self):
        rows = importer.read_rows(GERMAN, delimiter=";")
        self.assertEqual([r.amount for r in rows], [Decimal("-1234.50"), Decimal("2500.00")])
        self.assertEqual(rows[0].date, date(2024, 3, 15))

    def test_missing_column(self):
        with self.assertRaises(ImportFormatError) as ctx:
            importer.read_rows("date,amount\n2024-01-01,5\n")
        self.assertEqual(ctx.exception.line, 1)

    def test_bad_amount_reports_the_line(self):
        with self.assertRaises(ImportFormatError) as ctx:
            importer.read_rows("date,description,amount\n2024-01-01,ok,5\n2024-01-02,bad,five\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_thousands_with_commas_in_a_file(self):
        rows = importer.read_rows('date,description,amount\n2024-01-01,Bonus,"1,500"\n2024-01-02,Car,"(12,345)"\n')
        self.assertEqual([r.amount for r in rows], [Decimal("1500"), Decimal("-12345")])


class TransactionTests(unittest.TestCase):
    def test_signs_and_default_accounts(self):
        txs = importer.load_statement(STATEMENT)
        self.assertEqual([tx.id for tx in txs], ["imp-0001", "imp-0002", "imp-0003", "imp-0004"])
        deposit, _invoice, rent, coffee = txs
        self.assertEqual([(p.account, str(p.amount.amount)) for p in deposit.postings],
                         [("1000", "5000.00"), ("3000", "-5000.00")])
        self.assertEqual([(p.account, str(p.amount.amount)) for p in rent.postings],
                         [("1000", "-800.00"), ("5000", "800.00")])
        self.assertEqual(coffee.postings[1].account, "5900")

    def test_options(self):
        txs = importer.load_statement("date,description,amount\n2024-01-01,Gift,10\n", bank="1100", currency="USD", income="4100")
        self.assertEqual(txs[0].postings[0].account, "1100")
        self.assertEqual(txs[0].postings[1].account, "4100")
        self.assertEqual(txs[0].postings[0].amount.currency, "USD")


if __name__ == "__main__":
    unittest.main()
