"""Order construction helper for the hidden checks (independent of the visible tests)."""

from datetime import date

from shop.customers import Customer
from shop.orders import add_line, new_order
from shop.products import get_product


def order_with(items, tier="bronze", country="DE", coupon=None, exempt=False, placed_on=date(2024, 3, 1)):
    cust = Customer("h900", "Hidden Buyer", "h900@example.org", tier, country, date(2020, 1, 1), exempt)
    order = new_order("H-1", cust, coupon=coupon, ship_country=country, placed_on=placed_on)
    for sku, qty in items:
        add_line(order, get_product(sku), qty)
    return order
