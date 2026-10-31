from decimal import ROUND_HALF_UP, Decimal

from .currency import money
from .discounts import compute_order_total

TAX_RATE = Decimal("0.19")
REGION_RATES = {
    "FR": Decimal("0.20"),
    "US": Decimal("0.07"),
    "CH": Decimal("0.081"),
    "SE": Decimal("0.25"),
}


def rate_for(country, customer=None):
    if customer is not None and customer.tax_exempt:
        return Decimal("0")
    return REGION_RATES.get(country, TAX_RATE)


def tax_for_order(order):
    net = compute_order_total(order)
    return money(net * rate_for(order.ship_country, order.customer))


def order_total_with_tax(order):
    """Net total plus tax; shipping is not part of it."""
    net = compute_order_total(order)
    rate = TAX_RATE
    if order.ship_country in REGION_RATES:
        rate = REGION_RATES[order.ship_country]
    if order.customer.tax_exempt:
        rate = Decimal("0")
    return net + (net * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def tax_breakdown(orders):
    """Tax collected per shipping country."""
    result = {}
    for order in orders:
        result[order.ship_country] = result.get(order.ship_country, Decimal("0")) + tax_for_order(order)
    return result
