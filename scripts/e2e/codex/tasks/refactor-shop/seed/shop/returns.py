from decimal import Decimal

from .currency import money
from .discounts import order_subtotal
from .tax import order_total_with_tax

RETURN_WINDOW_DAYS = 30
RESTOCKING_FEE_RATE = Decimal("0.10")


def can_return(order, today):
    if order.placed_on is None or order.status == "cancelled":
        return False
    return (today - order.placed_on).days <= RETURN_WINDOW_DAYS


def refund_amount(order, sku, qty):
    """Refund for returning qty units of sku: its share of net + tax, minus the restocking fee."""
    line = None
    for candidate in order.lines:
        if candidate.product.sku == sku:
            line = candidate
    if line is None:
        raise KeyError("order %s has no line %s" % (order.order_id, sku))
    if qty <= 0 or qty > line.qty:
        raise ValueError("cannot return %d of %d" % (qty, line.qty))
    share = (line.product.price * qty) / order_subtotal(order)
    base = order_total_with_tax(order) * share
    fee = money(base * RESTOCKING_FEE_RATE)
    return money(base) - fee
