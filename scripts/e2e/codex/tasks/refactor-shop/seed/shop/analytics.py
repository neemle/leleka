from collections import Counter
from decimal import Decimal

from .currency import money
from .orders import calc_total, parse_order_date
from .tax import order_total_with_tax


def month_key(order):
    if order.placed_on is None:
        return "unknown"
    return "%04d-%02d" % (order.placed_on.year, order.placed_on.month)


def revenue_by_month(orders):
    result = {}
    for o in orders:
        key = month_key(o)
        result[key] = result.get(key, Decimal("0")) + calc_total(o)
    return result


def orders_between(orders, start_text, end_text):
    """Orders placed from start to end, both ends included."""
    start = parse_order_date(start_text)
    end = parse_order_date(end_text)
    return [o for o in orders if o.placed_on is not None and start <= o.placed_on <= end]


def top_products(orders, n=3):
    counts = Counter()
    for o in orders:
        for line in o.lines:
            counts[line.product.sku] += line.qty
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:n]


def average_order_value(orders):
    if not orders:
        return Decimal("0.00")
    return money(sum((calc_total(o) for o in orders), Decimal("0")) / len(orders))


def best_customers(orders, n=3):
    spend = {}
    for o in orders:
        spend[o.customer.cid] = spend.get(o.customer.cid, Decimal("0")) + order_total_with_tax(o)
    ranked = sorted(spend.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:n]


def repeat_customer_ids(orders):
    seen = Counter(o.customer.cid for o in orders)
    return sorted(cid for cid, n in seen.items() if n > 1)
