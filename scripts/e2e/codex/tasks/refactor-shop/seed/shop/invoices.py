import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import List, Tuple

from .currency import fmt_money, money
from .discounts import (
    COUPON_FLAT,
    COUPON_FLAT_MIN_SUBTOTAL,
    COUPON_PERCENT,
    TIER_RATES,
    VOLUME_DISCOUNT_MIN_QTY,
    VOLUME_DISCOUNT_RATE,
)
from .shipping import (
    FREE_SHIPPING_THRESHOLD,
    FREE_WEIGHT_KG,
    HOME_COUNTRY,
    INTERNATIONAL_SURCHARGE,
    PER_KG_RATE,
    SHIPPING_FLAT,
)
from .tax import REGION_RATES, TAX_RATE

INVOICE_DUE_DAYS = 14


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


def parse_due_date(text):
    m = re.match(r"^\s*(\d{4})[-/](\d{2})[-/](\d{2})\s*$", text)
    if not m:
        raise ValueError("bad due date: %r" % text)
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))


def build_invoice(order, issued=None):
    if issued is None:
        issued = order.placed_on
    if issued is None:
        raise ValueError("order %s has no date" % order.order_id)
    sub = Decimal("0")
    vol = Decimal("0")
    rows = []
    for ln in order.lines:
        amount = ln.product.price * ln.qty
        sub += amount
        rows.append((ln.product.sku, ln.qty, amount))
        if ln.qty >= VOLUME_DISCOUNT_MIN_QTY:
            vol += money(amount * VOLUME_DISCOUNT_RATE)
    rest = sub - vol
    tier = money(rest * TIER_RATES.get(order.customer.tier, 0))
    rest -= tier
    coupon = Decimal("0")
    code = (order.coupon or "").upper()
    if code in COUPON_PERCENT:
        coupon = money(rest * COUPON_PERCENT[code])
    elif code in COUPON_FLAT and sub >= COUPON_FLAT_MIN_SUBTOTAL:
        coupon = min(COUPON_FLAT[code], rest)
    discount = vol + tier + coupon
    net = sub - discount
    vat = REGION_RATES.get(order.ship_country, TAX_RATE)
    if order.customer.tax_exempt:
        vat = Decimal("0")
    tax = money(net * vat)
    ship = Decimal("0.00")
    if rows and net < FREE_SHIPPING_THRESHOLD:
        ship = SHIPPING_FLAT
        kg = Decimal("0")
        for ln in order.lines:
            kg += ln.product.weight_kg * ln.qty
        if kg > FREE_WEIGHT_KG:
            ship += money((kg - FREE_WEIGHT_KG) * PER_KG_RATE)
        if order.ship_country != HOME_COUNTRY:
            ship += INTERNATIONAL_SURCHARGE
    due = issued + timedelta(days=INVOICE_DUE_DAYS)
    return Invoice(
        number=invoice_number(order),
        order_id=order.order_id,
        customer_name=order.customer.name,
        rows=rows,
        subtotal=sub,
        discount=discount,
        tax=tax,
        shipping=ship,
        total=net + tax + ship,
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
    return parse_due_date(today_text) > parse_due_date(inv.due)
