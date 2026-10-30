from decimal import ROUND_HALF_UP, Decimal

from .currency import fmt_money, money

VOLUME_DISCOUNT_MIN_QTY = 10
VOLUME_DISCOUNT_RATE = Decimal("0.05")
TIER_RATES = {
    "bronze": Decimal("0"),
    "silver": Decimal("0.03"),
    "gold": Decimal("0.07"),
    "platinum": Decimal("0.10"),
}
COUPON_PERCENT = {"WELCOME10": Decimal("0.10"), "SPRING15": Decimal("0.15")}
COUPON_FLAT = {"SAVE5": Decimal("5.00"), "BULK20": Decimal("20.00")}
COUPON_FLAT_MIN_SUBTOTAL = Decimal("50.00")


def order_subtotal(order):
    total = Decimal("0")
    for line in order.lines:
        total += line.product.price * line.qty
    return total


def volume_discount(order):
    total = Decimal("0")
    for line in order.lines:
        if line.qty >= VOLUME_DISCOUNT_MIN_QTY:
            total += money(line.product.price * line.qty * VOLUME_DISCOUNT_RATE)
    return total


def tier_discount(order, base):
    rate = TIER_RATES.get(order.customer.tier, Decimal("0"))
    return money(base * rate)


def coupon_discount(order, base, subtotal):
    code = (order.coupon or "").upper()
    if code in COUPON_PERCENT:
        return money(base * COUPON_PERCENT[code])
    if code in COUPON_FLAT and subtotal >= COUPON_FLAT_MIN_SUBTOTAL:
        return min(COUPON_FLAT[code], base)
    return Decimal("0")


def discount_for_order(order):
    sub = order_subtotal(order)
    vol = volume_discount(order)
    tier = tier_discount(order, sub - vol)
    coupon = coupon_discount(order, sub - vol - tier, sub)
    return vol + tier + coupon


def describe_discount(order):
    sub = order_subtotal(order)
    vol = volume_discount(order)
    tier = tier_discount(order, sub - vol)
    coupon = coupon_discount(order, sub - vol - tier, sub)
    parts = []
    if vol:
        parts.append("volume %s" % fmt_money(vol))
    if tier:
        parts.append("tier %s" % fmt_money(tier))
    if coupon:
        parts.append("coupon %s" % fmt_money(coupon))
    return ", ".join(parts) if parts else "none"


def compute_order_total(order):
    """Net total: goods minus discounts, before tax and shipping."""
    sub = Decimal("0")
    vol = Decimal("0")
    for line in order.lines:
        amount = line.product.price * line.qty
        sub += amount
        if line.qty >= VOLUME_DISCOUNT_MIN_QTY:
            vol += (amount * VOLUME_DISCOUNT_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    after = sub - vol
    after -= money(after * TIER_RATES.get(order.customer.tier, Decimal("0")))
    code = (order.coupon or "").upper()
    if code in COUPON_PERCENT:
        after -= money(after * COUPON_PERCENT[code])
    elif code in COUPON_FLAT and sub >= COUPON_FLAT_MIN_SUBTOTAL:
        after -= min(COUPON_FLAT[code], after)
    return after
