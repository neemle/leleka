from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import List, Tuple

from .config import resolve
from .currency import fmt_money
from .dates import parse_date
from .pricing import price_order


@dataclass
class Invoice:
    number: str
    order_id: str
    customer_name: str
    rows: List[Tuple[str, int, Decimal]]
    subtotal: Decimal
    discount: Decimal
    tax: Decimal
    shipping: Decimal
    total: Decimal
    issued: str
    due: str


def invoice_number(order):
    digits = "".join(ch for ch in order.order_id if ch.isdigit())
    return "INV-" + digits.zfill(5)


def build_invoice(order, issued=None, config=None):
    cfg = resolve(config)
    if issued is None:
        issued = order.placed_on
    if issued is None:
        raise ValueError("order %s has no date" % order.order_id)
    price = price_order(order, cfg)
    rows = [(ln.product.sku, ln.qty, ln.product.price * ln.qty) for ln in order.lines]
    due = issued + timedelta(days=cfg.invoice_due_days)
    return Invoice(
        number=invoice_number(order),
        order_id=order.order_id,
        customer_name=order.customer.name,
        rows=rows,
        subtotal=price.subtotal,
        discount=price.discount,
        tax=price.tax,
        shipping=price.shipping,
        total=price.total,
        issued=issued.isoformat(),
        due=due.isoformat(),
    )


def format_invoice(inv):
    out = ["Invoice %s for %s" % (inv.number, inv.customer_name)]
    for sku, qty, amount in inv.rows:
        out.append("  %-6s x%-3d %10s" % (sku, qty, fmt_money(amount)))
    out.append("  subtotal %s" % fmt_money(inv.subtotal))
    if inv.discount:
        out.append("  discount -%s" % fmt_money(inv.discount))
    out.append("  tax %s" % fmt_money(inv.tax))
    out.append("  shipping %s" % fmt_money(inv.shipping))
    out.append("  TOTAL %s EUR, due %s" % (fmt_money(inv.total), inv.due))
    return "\n".join(out)


def is_overdue(inv, today_text):
    return parse_date(today_text) > parse_date(inv.due)
