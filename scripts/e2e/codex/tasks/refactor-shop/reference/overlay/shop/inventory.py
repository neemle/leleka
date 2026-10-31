from .config import resolve


class OutOfStock(Exception):
    pass


class Inventory:
    def __init__(self, stock=None):
        self.stock = dict(stock or {})
        self.reserved = {}

    def available(self, sku):
        return self.stock.get(sku, 0) - self.reserved.get(sku, 0)

    def restock(self, sku, qty):
        self.stock[sku] = self.stock.get(sku, 0) + qty

    def reserve(self, sku, qty):
        if qty > self.available(sku):
            raise OutOfStock("%s: wanted %d, have %d" % (sku, qty, self.available(sku)))
        self.reserved[sku] = self.reserved.get(sku, 0) + qty

    def release(self, sku, qty):
        have = self.reserved.get(sku, 0)
        self.reserved[sku] = max(have - qty, 0)

    def ship(self, sku, qty):
        self.stock[sku] = self.stock.get(sku, 0) - qty
        self.release(sku, qty)


def low_stock(inv, threshold=None, config=None):
    if threshold is None:
        threshold = resolve(config).low_stock_threshold
    return sorted(sku for sku in inv.stock if inv.available(sku) <= threshold)


def reserve_order(inv, order):
    done = []
    try:
        for line in order.lines:
            inv.reserve(line.product.sku, line.qty)
            done.append(line)
    except OutOfStock:
        for line in done:
            inv.release(line.product.sku, line.qty)
        raise

