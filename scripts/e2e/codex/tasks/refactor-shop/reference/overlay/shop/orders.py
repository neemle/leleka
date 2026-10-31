from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import List, Optional

from .config import resolve
from .currency import fmt_money
from .customers import Customer
from .pricing import price_order
from .products import Product


@dataclass
class OrderLine:
    product: Product
    qty: int


@dataclass
class Order:
    order_id: str
    customer: Customer
    lines: List[OrderLine] = field(default_factory=list)
    coupon: Optional[str] = None
    ship_country: str = "DE"
    placed_on: Optional[date] = None
    status: str = "new"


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


def order_summary(order, config=None):
    return "Order %s: %d lines, total %s EUR" % (
        order.order_id,
        len(order.lines),
        fmt_money(price_order(order, resolve(config)).total),
    )
