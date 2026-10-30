from .currency import money
from .discounts import discount_for_order, order_subtotal
from .orders import calc_total
from .shipping import shipping_cost
from .tax import tax_for_order

CSV_HEADER = ("order_id", "customer", "date", "subtotal", "discount", "tax", "shipping", "total")


def order_row(order):
    when = order.placed_on.isoformat() if order.placed_on else ""
    return [
        order.order_id,
        order.customer.cid,
        when,
        str(money(order_subtotal(order))),
        str(money(discount_for_order(order))),
        str(money(tax_for_order(order))),
        str(money(shipping_cost(order))),
        str(money(calc_total(order))),
    ]


def orders_to_csv(orders):
    rows = [",".join(CSV_HEADER)]
    for order in orders:
        rows.append(",".join(order_row(order)))
    return "\n".join(rows) + "\n"


def column_sums(orders):
    sums = [money(0)] * 5
    for order in orders:
        for i, cell in enumerate(order_row(order)[3:]):
            sums[i] = sums[i] + money(cell)
    return dict(zip(CSV_HEADER[3:], sums))
