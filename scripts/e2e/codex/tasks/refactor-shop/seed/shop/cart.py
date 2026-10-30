from .currency import money
from .discounts import compute_order_total
from .orders import add_line, new_order
from .products import get_product
from .shipping import shipping_cost
from .tax import tax_for_order


class Cart:
    """A basket that is not an order yet; used by the quote screen."""

    def __init__(self, customer, country=None, coupon=None):
        self.customer = customer
        self.country = country or customer.country
        self.coupon = coupon
        self.items = {}

    def add(self, sku, qty=1):
        get_product(sku)
        self.items[sku] = self.items.get(sku, 0) + qty

    def remove(self, sku):
        return self.items.pop(sku, None) is not None

    def count(self):
        return sum(self.items.values())

    def to_order(self, order_id, placed_on=None):
        order = new_order(
            order_id,
            self.customer,
            coupon=self.coupon,
            ship_country=self.country,
            placed_on=placed_on,
        )
        for sku in sorted(self.items):
            add_line(order, get_product(sku), self.items[sku])
        return order

    def estimate(self):
        order = self.to_order("CART")
        net = compute_order_total(order)
        tax = tax_for_order(order)
        ship = shipping_cost(order)
        return {
            "net": money(net),
            "tax": money(tax),
            "shipping": money(ship),
            "total": money(net + tax + ship),
        }
