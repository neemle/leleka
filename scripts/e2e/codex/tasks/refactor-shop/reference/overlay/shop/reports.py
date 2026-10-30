from decimal import Decimal

from .config import resolve
from .currency import fmt_money, fmt_pct
from .customers import suggest_tier
from .dates import parse_date
from .inventory import low_stock
from .pricing import price_order
from .util import truncate


def _try_parse(text):
    try:
        return parse_date(text or "")
    except ValueError:
        return None


def sales_report(orders, config=None):
    cfg = resolve(config)
    lines = ["SALES REPORT", "=" * 40]
    grand = Decimal("0")
    for o in sorted(orders, key=lambda o: o.order_id):
        total = price_order(o, cfg).total
        grand += total
        lines.append("%-8s %-16s %12s" % (o.order_id, truncate(o.customer.name, 16), fmt_money(total)))
    lines.append("-" * 40)
    lines.append("%-25s %12s" % ("TOTAL", fmt_money(grand)))
    lines.append("%d orders" % len(orders))
    return "\n".join(lines)


def customer_report(customers, orders, config=None):
    cfg = resolve(config)
    lines = ["CUSTOMER REPORT", "=" * 40]
    for c in sorted(customers, key=lambda c: c.cid):
        mine = [o for o in orders if o.customer.cid == c.cid]
        prices = [price_order(o, cfg) for o in mine]
        spend = sum((p.subtotal - p.discount + p.tax for p in prices), Decimal("0"))
        line = "%-5s %-14s %-9s %2d orders %10s" % (
            c.cid,
            truncate(c.name, 14),
            c.tier,
            len(mine),
            fmt_money(spend),
        )
        better = suggest_tier(spend, config=cfg)
        if better != c.tier and better != "bronze":
            line += "  suggest %s" % better
        lines.append(line)
    return "\n".join(lines)


def inventory_report(inv, catalog, config=None):
    cfg = resolve(config)
    lines = ["INVENTORY REPORT", "=" * 40]
    low = set(low_stock(inv, config=cfg))
    value = Decimal("0")
    for p in sorted(catalog, key=lambda p: p.sku):
        have = inv.available(p.sku)
        value += p.price * max(have, 0)
        flag = " LOW" if p.sku in low else ""
        lines.append("%-6s %-22s %5d%s" % (p.sku, truncate(p.name, 22), have, flag))
    lines.append("stock value %s" % fmt_money(value))
    return "\n".join(lines)


def tax_summary(orders, config=None):
    cfg = resolve(config)
    lines = ["TAX SUMMARY", "=" * 40]
    all_net = Decimal("0")
    all_tax = Decimal("0")
    for cc in sorted(set(o.ship_country for o in orders)):
        net = Decimal("0")
        tax = Decimal("0")
        for o in orders:
            if o.ship_country == cc:
                price = price_order(o, cfg)
                net += price.subtotal - price.discount
                tax += price.tax
        rate = tax / net if net else Decimal("0")
        lines.append("%-3s net %10s tax %9s (%s)" % (cc, fmt_money(net), fmt_money(tax), fmt_pct(rate)))
        all_net += net
        all_tax += tax
    lines.append("ALL net %10s tax %9s" % (fmt_money(all_net), fmt_money(all_tax)))
    return "\n".join(lines)


def aging_report(invoices, today_text, config=None):
    cfg = resolve(config)
    days = cfg.aging_bucket_days
    lines = ["AGING REPORT as of %s" % today_text, "=" * 40]
    today = _try_parse(today_text)
    for inv in sorted(invoices, key=lambda i: i.number):
        due = _try_parse(inv.due)
        if due is None or today is None:
            bucket = "n/a"
        else:
            late = (today - due).days
            if late <= 0:
                bucket = "current"
            elif late <= days:
                bucket = "1-%d days" % days
            else:
                bucket = "over %d days" % days
        lines.append("%-10s %-12s %10s  %s" % (inv.number, inv.due, fmt_money(inv.total), bucket))
    return "\n".join(lines)
