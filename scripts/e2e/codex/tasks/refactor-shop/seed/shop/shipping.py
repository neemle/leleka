from decimal import Decimal

from .currency import money
from .discounts import compute_order_total

FREE_SHIPPING_THRESHOLD = Decimal("100.00")
SHIPPING_FLAT = Decimal("6.50")
FREE_WEIGHT_KG = Decimal("5")
PER_KG_RATE = Decimal("1.20")
INTERNATIONAL_SURCHARGE = Decimal("8.00")
HOME_COUNTRY = "DE"


def parcel_weight(order):
    return sum((line.product.weight_kg * line.qty for line in order.lines), Decimal("0"))


def is_free_shipping(order):
    return compute_order_total(order) >= FREE_SHIPPING_THRESHOLD


def shipping_cost(order):
    if not order.lines:
        return Decimal("0.00")
    if is_free_shipping(order):
        return Decimal("0.00")
    cost = SHIPPING_FLAT
    over = parcel_weight(order) - FREE_WEIGHT_KG
    if over > 0:
        cost += money(over * PER_KG_RATE)
    if order.ship_country != HOME_COUNTRY:
        cost += INTERNATIONAL_SURCHARGE
    return cost


def estimate_zone_v1(country):
    """Zone lookup used before the international surcharge existed."""
    if country == "DE":
        return 1
    if country in ("FR", "NL", "BE", "AT"):
        return 2
    return 3
