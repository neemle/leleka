from .config import resolve
from .currency import money
from .pricing import price_order

CSV_HEADER = ("order_id", "customer", "date", "subtotal", "discount", "tax", "shipping", "total")


def order_row(order, config=None):
    price = price_order(order, resolve(config))
    when = order.placed_on.isoformat() if order.placed_on else ""
    return [
        order.order_id,
        order.customer.cid,
        when,
        str(money(price.subtotal)),
        str(money(price.discount)),
        str(money(price.tax)),
        str(money(price.shipping)),
        str(money(price.total)),
    ]


def orders_to_csv(orders, config=None):
    rows = [",".join(CSV_HEADER)]
    for order in orders:
        rows.append(",".join(order_row(order, config)))
    return "\n".join(rows) + "\n"


def column_sums(orders):
    sums = [money(0)] * 5
    for order in orders:
        for i, cell in enumerate(order_row(order)[3:]):
            sums[i] = sums[i] + money(cell)
    return dict(zip(CSV_HEADER[3:], sums))
