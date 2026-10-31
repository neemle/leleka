from decimal import Decimal

from .config import resolve
from .pricing import price_order, tax_rate_for


def rate_for(country, customer=None, config=None):
    exempt = customer is not None and customer.tax_exempt
    return tax_rate_for(country, exempt, resolve(config))


def tax_for_order(order, config=None):
    return price_order(order, resolve(config)).tax


def tax_breakdown(orders, config=None):
    """Tax collected per shipping country."""
    cfg = resolve(config)
    result = {}
    for order in orders:
        result[order.ship_country] = result.get(order.ship_country, Decimal("0")) + tax_for_order(order, cfg)
    return result
