import re

from .config import resolve

KNOWN_COUNTRIES = ("DE", "FR", "US", "CZ", "SE", "CH", "AT", "NL")


class ValidationError(ValueError):
    pass


def validate_order(order, config=None):
    """Return a list of problems; an empty list means the order is fine."""
    cfg = resolve(config)
    problems = []
    if not order.lines:
        problems.append("order has no lines")
    if len(order.lines) > cfg.max_order_lines:
        problems.append("too many lines: %d" % len(order.lines))
    for line in order.lines:
        if line.qty > cfg.max_line_qty:
            problems.append("%s: quantity %d exceeds %d" % (line.product.sku, line.qty, cfg.max_line_qty))
        if not line.product.active:
            problems.append("%s: product is not active" % line.product.sku)
    if order.ship_country not in KNOWN_COUNTRIES:
        problems.append("unknown country: %s" % order.ship_country)
    if order.coupon and not re.match(r"^[A-Z]+[0-9]+$", order.coupon.upper()):
        problems.append("malformed coupon: %s" % order.coupon)
    return problems


def ensure_valid(order):
    problems = validate_order(order)
    if problems:
        raise ValidationError("; ".join(problems))
