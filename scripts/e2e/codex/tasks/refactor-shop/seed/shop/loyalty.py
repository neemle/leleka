from decimal import Decimal

from .currency import money
from .discounts import compute_order_total

LOYALTY_POINTS_PER_UNIT = 1
TIER_MULTIPLIERS = {
    "bronze": Decimal("1"),
    "silver": Decimal("1.25"),
    "gold": Decimal("1.5"),
    "platinum": Decimal("2"),
}
POINT_VALUE = Decimal("0.01")


def points_for_order(order):
    """Whole points earned on the net total of an order."""
    net = compute_order_total(order)
    mult = TIER_MULTIPLIERS.get(order.customer.tier, Decimal("1"))
    return int(net * LOYALTY_POINTS_PER_UNIT * mult)


def redeem_value(points):
    return money(points * POINT_VALUE)
