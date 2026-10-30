from decimal import Decimal

from .config import resolve
from .pricing import price_order


def parcel_weight(order):
    return sum((line.product.weight_kg * line.qty for line in order.lines), Decimal("0"))


def is_free_shipping(order, config=None):
    cfg = resolve(config)
    price = price_order(order, cfg)
    return price.subtotal - price.discount >= cfg.free_shipping_threshold


def shipping_cost(order, config=None):
    return price_order(order, resolve(config)).shipping
