import sys

from . import reports
from .analytics import average_order_value, revenue_by_month, top_products
from .currency import fmt_money
from .discounts import describe_discount
from .export import orders_to_csv
from .invoices import build_invoice, format_invoice
from .loyalty import points_for_order, redeem_value
from .notifications import order_confirmation
from .orders import order_summary
from .products import default_catalog
from .sample import load_demo

USAGE = """usage: python -m shop.cli COMMAND [ARGS]

commands:
  report sales|customers|inventory|tax
  report aging TODAY
  invoice ORDER_ID
  points ORDER_ID
  quote ORDER_ID
  confirm ORDER_ID
  stats
  export
"""


def _find(orders, order_id):
    for o in orders:
        if o.order_id == order_id:
            return o
    return None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    customers, orders, inv = load_demo()
    cmd = args[0]
    if cmd == "report" and len(args) >= 2:
        which = args[1]
        if which == "sales":
            print(reports.sales_report(orders))
        elif which == "customers":
            print(reports.customer_report(customers, orders))
        elif which == "inventory":
            print(reports.inventory_report(inv, default_catalog()))
        elif which == "tax":
            print(reports.tax_summary(orders))
        elif which == "aging" and len(args) >= 3:
            print(reports.aging_report([build_invoice(o) for o in orders], args[2]))
        else:
            print("unknown report: %s" % which, file=sys.stderr)
            return 2
        return 0
    if cmd == "stats" and len(args) == 1:
        for month, total in sorted(revenue_by_month(orders).items()):
            print("%s  %s" % (month, fmt_money(total)))
        print("average order %s" % fmt_money(average_order_value(orders)))
        print("top products: " + ", ".join("%s x%d" % (sku, n) for sku, n in top_products(orders)))
        return 0
    if cmd == "export" and len(args) == 1:
        sys.stdout.write(orders_to_csv(orders))
        return 0
    if cmd in ("invoice", "points", "quote", "confirm") and len(args) == 2:
        order = _find(orders, args[1])
        if order is None:
            print("no such order: %s" % args[1], file=sys.stderr)
            return 1
        if cmd == "invoice":
            print(format_invoice(build_invoice(order)))
        elif cmd == "points":
            pts = points_for_order(order)
            print("%s earns %d points (worth %s EUR)" % (order.order_id, pts, redeem_value(pts)))
        elif cmd == "quote":
            print(order_summary(order))
            print("discount: %s" % describe_discount(order))
        else:
            print(order_confirmation(order))
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
