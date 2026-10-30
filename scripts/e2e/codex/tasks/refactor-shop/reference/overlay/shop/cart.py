from .config import resolve
from .orders import add_line, new_order
from .pricing import price_order
from .products import get_product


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

    def estimate(self, config=None):
        price = price_order(self.to_order("CART"), resolve(config))
        return {
            "net": price.subtotal - price.discount,
            "tax": price.tax,
            "shipping": price.shipping,
            "total": price.total,
        }
