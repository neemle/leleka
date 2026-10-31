from .config import resolve
from .currency import fmt_money
from .pricing import discount_parts, price_order


def discount_for_order(order, config=None):
    return price_order(order, resolve(config)).discount


def describe_discount(order, config=None):
    volume, tier, coupon = discount_parts(order, resolve(config))
    parts = []
    if volume:
        parts.append("volume %s" % fmt_money(volume))
    if tier:
        parts.append("tier %s" % fmt_money(tier))
    if coupon:
        parts.append("coupon %s" % fmt_money(coupon))
    return ", ".join(parts) if parts else "none"
