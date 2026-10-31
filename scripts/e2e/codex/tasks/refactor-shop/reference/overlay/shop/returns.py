from .config import resolve
from .currency import money
from .pricing import price_order


def can_return(order, today, config=None):
    if order.placed_on is None or order.status == "cancelled":
        return False
    return (today - order.placed_on).days <= resolve(config).return_window_days


def refund_amount(order, sku, qty, config=None):
    """Refund for returning qty units of sku: its share of net + tax, minus the restocking fee."""
    cfg = resolve(config)
    line = None
    for candidate in order.lines:
        if candidate.product.sku == sku:
            line = candidate
    if line is None:
        raise KeyError("order %s has no line %s" % (order.order_id, sku))
    if qty <= 0 or qty > line.qty:
        raise ValueError("cannot return %d of %d" % (qty, line.qty))
    price = price_order(order, cfg)
    share = (line.product.price * qty) / price.subtotal
    base = (price.subtotal - price.discount + price.tax) * share
    fee = money(base * cfg.restocking_fee_rate)
    return money(base) - fee
