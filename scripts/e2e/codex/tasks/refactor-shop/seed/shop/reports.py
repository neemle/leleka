from datetime import date
from decimal import Decimal

from .currency import fmt_money, fmt_pct
from .customers import suggest_tier
from .discounts import compute_order_total
from .inventory import low_stock
from .orders import calc_total
from .tax import order_total_with_tax, tax_for_order
from .util import truncate

AGING_BUCKET_DAYS = 30
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _to_date(text):
    text = (text or "").strip()
    try:
        if "-" in text:
            y, m, d = text.split("-")
            return date(int(y), int(m), int(d))
        if "/" in text:
            d, m, y = text.split("/")
            return date(int(y), int(m), int(d))
        if "," in text:
            md, y = text.split(",")
            mon, d = md.split()
            return date(int(y), MONTHS.index(mon[:3].title()) + 1, int(d))
    except ValueError:
        return None
    return None


def sales_report(orders):
    print("SALES REPORT")
    print("=" * 40)
    grand = Decimal("0")
    for o in sorted(orders, key=lambda o: o.order_id):
        total = calc_total(o)
        grand += total
        print("%-8s %-16s %12s" % (o.order_id, truncate(o.customer.name, 16), fmt_money(total)))
    print("-" * 40)
    print("%-25s %12s" % ("TOTAL", fmt_money(grand)))
    print("%d orders" % len(orders))


def customer_report(customers, orders):
    print("CUSTOMER REPORT")
    print("=" * 40)
    for c in sorted(customers, key=lambda c: c.cid):
        mine = [o for o in orders if o.customer.cid == c.cid]
        spend = sum((order_total_with_tax(o) for o in mine), Decimal("0"))
        line = "%-5s %-14s %-9s %2d orders %10s" % (
            c.cid,
            truncate(c.name, 14),
            c.tier,
            len(mine),
            fmt_money(spend),
        )
        better = suggest_tier(spend)
        if better != c.tier and better != "bronze":
            line += "  suggest %s" % better
        print(line)


def inventory_report(inv, catalog):
    print("INVENTORY REPORT")
    print("=" * 40)
    low = set(low_stock(inv))
    value = Decimal("0")
    for p in sorted(catalog, key=lambda p: p.sku):
        have = inv.available(p.sku)
        value += p.price * max(have, 0)
        flag = " LOW" if p.sku in low else ""
        print("%-6s %-22s %5d%s" % (p.sku, truncate(p.name, 22), have, flag))
    print("stock value %s" % fmt_money(value))


def tax_summary(orders):
    print("TAX SUMMARY")
    print("=" * 40)
    countries = sorted(set(o.ship_country for o in orders))
    all_net = Decimal("0")
    all_tax = Decimal("0")
    for cc in countries:
        net = Decimal("0")
        tax = Decimal("0")
        for o in orders:
            if o.ship_country == cc:
                net += compute_order_total(o)
                tax += tax_for_order(o)
        rate = tax / net if net else Decimal("0")
        print("%-3s net %10s tax %9s (%s)" % (cc, fmt_money(net), fmt_money(tax), fmt_pct(rate)))
        all_net += net
        all_tax += tax
    print("ALL net %10s tax %9s" % (fmt_money(all_net), fmt_money(all_tax)))


def aging_report(invoices, today_text):
    print("AGING REPORT as of %s" % today_text)
    print("=" * 40)
    today = _to_date(today_text)
    for inv in sorted(invoices, key=lambda i: i.number):
        due = _to_date(inv.due)
        if due is None or today is None:
            bucket = "n/a"
        else:
            late = (today - due).days
            if late <= 0:
                bucket = "current"
            elif late <= AGING_BUCKET_DAYS:
                bucket = "1-%d days" % AGING_BUCKET_DAYS
            else:
                bucket = "over %d days" % AGING_BUCKET_DAYS
        print("%-10s %-12s %10s  %s" % (inv.number, inv.due, fmt_money(inv.total), bucket))
