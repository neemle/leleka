"""Command line interface: ``python3 -m ledger.cli COMMAND STATEMENT.csv``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, TextIO

from .accounts import UnknownAccount, default_chart
from .exporter import format_amount, journal_to_json, transactions_to_csv, trial_balance_to_csv
from .importer import ImportFormatError, load_statement
from .journal import Journal
from .reports import monthly_totals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ledger", description="Inspect a bank statement as a double-entry ledger.")
    parser.add_argument("command", choices=["balance", "monthly", "trial", "export", "json"])
    parser.add_argument("file", help="statement CSV with columns date, description, amount[, category]")
    parser.add_argument("--bank", default="1000", help="account code of the bank account (default 1000)")
    parser.add_argument("--account", help="account to report on (default: the bank account)")
    parser.add_argument("--currency", default="EUR")
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--style", default="plain", choices=["plain", "parens", "german"])
    return parser


def main(argv: Optional[List[str]] = None, out: Optional[TextIO] = None) -> int:
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        text = Path(args.file).read_text(encoding="utf-8")
        transactions = load_statement(text, args.delimiter, bank=args.bank, currency=args.currency)
        journal = Journal(default_chart(), args.currency)
        journal.post_all(transactions)
        account = args.account or args.bank
        if args.command == "balance":
            print(format_amount(journal.balance(account), args.style), file=out)
        elif args.command == "monthly":
            for month, total in monthly_totals(journal, account).items():
                print("%s %s" % (month.strftime("%Y-%m"), format_amount(total, args.style)), file=out)
        elif args.command == "trial":
            out.write(trial_balance_to_csv(journal))
        elif args.command == "export":
            out.write(transactions_to_csv(journal.transactions()))
        else:
            print(journal_to_json(journal), file=out)
    except (OSError, ImportFormatError, UnknownAccount) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
