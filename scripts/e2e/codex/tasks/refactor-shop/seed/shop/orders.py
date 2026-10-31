from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import List, Optional

from .currency import fmt_money
from .customers import Cust
from .discounts import (
    COUPON_FLAT,
    COUPON_FLAT_MIN_SUBTOTAL,
    COUPON_PERCENT,
    TIER_RATES,
    VOLUME_DISCOUNT_MIN_QTY,
    VOLUME_DISCOUNT_RATE,
)
from .products import Product
from .shipping import (
    FREE_SHIPPING_THRESHOLD,
    FREE_WEIGHT_KG,
    HOME_COUNTRY,
    INTERNATIONAL_SURCHARGE,
    PER_KG_RATE,
    SHIPPING_FLAT,
)
from .tax import REGION_RATES, TAX_RATE


@dataclass
class OrderLine:
    product: Product
    qty: int


@dataclass
class Order:
    order_id: str
    customer: Cust
    lines: List[OrderLine] = field(default_factory=list)
    coupon: Optional[str] = None
    ship_country: str = "DE"
    placed_on: Optional[date] = None
    status: str = "new"


def parse_order_date(text):
    text = text.strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    raise ValueError("cannot parse order date: %r" % text)


def new_order(order_id, customer, coupon=None, ship_country=None, placed_on=None):
    return Order(
        order_id=order_id,
        customer=customer,
        coupon=coupon,
        ship_country=ship_country or customer.country,
        placed_on=placed_on,
    )


def add_line(order, product, qty):
    if qty <= 0:
        raise ValueError("quantity must be positive")
    for line in order.lines:
        if line.product.sku == product.sku:
            line.qty += qty
            return line
    line = OrderLine(product, qty)
    order.lines.append(line)
    return line


def remove_line(order, sku):
    before = len(order.lines)
    order.lines = [l for l in order.lines if l.product.sku != sku]
    return len(order.lines) != before


def order_weight(order):
    kg = Decimal("0")
    for line in order.lines:
        kg += line.product.weight_kg * line.qty
    return kg


def calc_total(order):
    """Grand total: goods - discounts + tax + shipping."""
    sub = Decimal("0")
    vol = Decimal("0")
    for ln in order.lines:
        amt = ln.product.price * ln.qty
        sub += amt
        if ln.qty >= VOLUME_DISCOUNT_MIN_QTY:
            vol += (amt * VOLUME_DISCOUNT_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    net = sub - vol
    tier_rate = TIER_RATES.get(order.customer.tier)
    if tier_rate:
        net -= (net * tier_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    code = (order.coupon or "").upper()
    if code in COUPON_PERCENT:
        net -= (net * COUPON_PERCENT[code]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    elif code in COUPON_FLAT and sub >= COUPON_FLAT_MIN_SUBTOTAL:
        net -= min(COUPON_FLAT[code], net)
    rate = REGION_RATES.get(order.ship_country, TAX_RATE)
    if order.customer.tax_exempt:
        rate = Decimal("0")
    tax = (net * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    ship = Decimal("0")
    if order.lines and net < FREE_SHIPPING_THRESHOLD:
        ship = SHIPPING_FLAT
        kg = order_weight(order)
        if kg > FREE_WEIGHT_KG:
            ship += ((kg - FREE_WEIGHT_KG) * PER_KG_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if order.ship_country != HOME_COUNTRY:
            ship += INTERNATIONAL_SURCHARGE
    return net + tax + ship


def order_summary(order):
    return "Order %s: %d lines, total %s EUR" % (
        order.order_id,
        len(order.lines),
        fmt_money(calc_total(order)),
    )


def old_order_summary(order):
    parts = ["%s x%d" % (l.product.sku, l.qty) for l in order.lines]
    return "%s (%s)" % (order.order_id, " ".join(parts))
