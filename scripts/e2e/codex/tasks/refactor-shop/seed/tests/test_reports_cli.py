import unittest

from helpers import render, run_cli
from shop import reports
from shop.invoices import build_invoice
from shop.inventory import Inventory
from shop.products import default_catalog
from shop.sample import STOCK, load_demo

SALES = [
            'SALES REPORT',
            '========================================',
            'O-1001   Anna Becker            139.74',
            'O-1002   Luc Martin              96.88',
            'O-1003   Joe Smith              132.68',
            'O-1004   Mira Novak              96.54',
            'O-1005   Acme GmbH              171.57',
            'O-1006   Sven Berg              105.50',
            'O-1007   Anna Becker             27.25',
            'O-1008   Joe Smith               31.61',
            '----------------------------------------',
            'TOTAL                           801.77',
            '8 orders',
        ]

CUSTOMERS = [
            'CUSTOMER REPORT',
            '========================================',
            'c001  Anna Becker    gold       2 orders     160.49',
            'c002  Luc Martin     silver     1 orders      82.38',
            'c003  Joe Smith      bronze     2 orders     149.79',
            'c004  Mira Novak     platinum   1 orders      82.04',
            'c005  Acme GmbH      silver     1 orders     171.57',
            'c006  Sven Berg      bronze     1 orders      91.00',
        ]

INVENTORY = [
            'INVENTORY REPORT',
            '========================================',
            'P-100  Notebook A5               40',
            'P-101  Ballpoint pens (10)      100',
            'P-102  Desk lamp                  8',
            'P-103  USB cable 1m              60',
            'P-104  Wireless mouse             3 LOW',
            'P-105  Mechanical keyboard        6',
            'P-106  Monitor stand             12',
            'P-107  Coffee beans 1kg          25',
            'P-108  Tea sampler                4 LOW',
            'P-109  Office chair               2 LOW',
            'P-110  Whiteboard 90x60           7',
            'P-111  E-book bundle            999',
            'P-112  Fax paper roll             0',
            'stock value 15,066.95',
        ]

TAX = [
            'TAX SUMMARY',
            '========================================',
            'CZ  net      68.94 tax     13.10 (19.0%)',
            'DE  net     306.44 tax     25.62 (8.4%)',
            'FR  net      68.65 tax     13.73 (20.0%)',
            'SE  net      72.80 tax     18.20 (25.0%)',
            'US  net     139.99 tax      9.80 (7.0%)',
            'ALL net     656.82 tax     80.45',
        ]

AGING = [
            'AGING REPORT as of 2024-04-10',
            '========================================',
            'INV-01001  2024-03-18       139.74  1-30 days',
            'INV-01002  2024-03-19        96.88  1-30 days',
            'INV-01003  2024-03-20       132.68  1-30 days',
            'INV-01004  2024-03-21        96.54  1-30 days',
            'INV-01005  2024-03-22       171.57  1-30 days',
            'INV-01006  2024-03-25       105.50  1-30 days',
            'INV-01007  2024-03-26        27.25  1-30 days',
            'INV-01008  2024-03-29        31.61  1-30 days',
        ]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.customers, self.orders, self.inv = load_demo()

    def test_sales_report(self):
        self.assertEqual(render(reports.sales_report, self.orders).splitlines(), SALES)

    def test_customer_report(self):
        text = render(reports.customer_report, self.customers, self.orders)
        self.assertEqual(text.splitlines(), CUSTOMERS)

    def test_inventory_report(self):
        text = render(reports.inventory_report, self.inv, default_catalog())
        self.assertEqual(text.splitlines(), INVENTORY)

    def test_tax_summary(self):
        self.assertEqual(render(reports.tax_summary, self.orders).splitlines(), TAX)

    def test_aging_report(self):
        invoices = [build_invoice(o) for o in self.orders]
        text = render(reports.aging_report, invoices, "2024-04-10")
        self.assertEqual(text.splitlines(), AGING)

    def test_aging_buckets(self):
        invoices = [build_invoice(o) for o in self.orders[:2]]
        early = render(reports.aging_report, invoices, "2024-03-10").splitlines()
        self.assertEqual([l.split()[-1] for l in early[2:]], ["current", "current"])
        late = render(reports.aging_report, invoices, "Jun 1, 2024").splitlines()
        self.assertEqual([" ".join(l.split()[3:]) for l in late[2:]], ["over 30 days", "over 30 days"])

    def test_aging_with_unreadable_date(self):
        invoices = [build_invoice(o) for o in self.orders[:1]]
        text = render(reports.aging_report, invoices, "someday")
        self.assertTrue(text.splitlines()[2].endswith("n/a"))

    def test_aging_accepts_day_first_dates(self):
        invoices = [build_invoice(o) for o in self.orders[:1]]
        text = render(reports.aging_report, invoices, "10/04/2024")
        self.assertTrue(text.splitlines()[2].endswith("1-30 days"))

    def test_empty_inventory_report(self):
        text = render(reports.inventory_report, Inventory(), default_catalog()[:1])
        self.assertEqual(text.splitlines()[-1], "stock value 0.00")
        self.assertEqual(Inventory(STOCK).available("P-111"), 999)


class CliTests(unittest.TestCase):
    def test_sales_report_output(self):
        code, out = run_cli("report", "sales")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), SALES)
        self.assertTrue(out.endswith("\n"))
        self.assertFalse(out.endswith("\n\n"))

    def test_other_reports(self):
        self.assertEqual(run_cli("report", "customers")[1].splitlines(), CUSTOMERS)
        self.assertEqual(run_cli("report", "inventory")[1].splitlines(), INVENTORY)
        self.assertEqual(run_cli("report", "tax")[1].splitlines(), TAX)

    def test_aging_report_output(self):
        code, out = run_cli("report", "aging", "2024-04-10")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), AGING)

    def test_invoice_command(self):
        code, out = run_cli("invoice", "O-1002")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[0], "Invoice INV-01002 for Luc Martin")
        self.assertEqual(out.splitlines()[-1], "  TOTAL 96.88 EUR, due 2024-03-19")

    def test_points_command(self):
        self.assertEqual(run_cli("points", "O-1001"), (0, "O-1001 earns 176 points (worth 1.76 EUR)\n"))

    def test_quote_command(self):
        code, out = run_cli("quote", "O-1005")
        self.assertEqual(out, "Order O-1005: 2 lines, total 171.57 EUR\ndiscount: tier 5.93, coupon 20.00\n")

    def test_confirm_command(self):
        code, out = run_cli("confirm", "O-1003")
        self.assertEqual(code, 0)
        self.assertIn("Total: 132.68 EUR", out)

    def test_errors_do_not_print_to_stdout(self):
        self.assertEqual(run_cli("invoice", "O-9999"), (1, ""))
        self.assertEqual(run_cli("report", "weather"), (2, ""))
        self.assertEqual(run_cli("frobnicate"), (2, ""))

    def test_help(self):
        code, out = run_cli()
        self.assertEqual(code, 0)
        self.assertIn("usage: python -m shop.cli", out)


if __name__ == "__main__":
    unittest.main()
