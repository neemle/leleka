from .config import resolve
from .currency import money
from .pricing import price_order


def points_for_order(order, config=None):
    """Whole points earned on the net total of an order."""
    cfg = resolve(config)
    price = price_order(order, cfg)
    net = price.subtotal - price.discount
    mult = cfg.loyalty_multipliers.get(order.customer.tier, 1)
    return int(net * cfg.loyalty_points_per_unit * mult)


def redeem_value(points, config=None):
    return money(points * resolve(config).loyalty_point_value)
