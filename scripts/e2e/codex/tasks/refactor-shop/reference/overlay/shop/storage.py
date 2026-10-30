from .customers import find_customer
from .dates import parse_date
from .orders import add_line, new_order
from .products import get_product


def parse_orders(text, customers):
    """Parse lines of ``order;customer;sku:qty,sku:qty;coupon;country;date``."""
    orders = []
    for raw in text.strip().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        order_id, cid, items, coupon, country, when = [f.strip() for f in raw.split(";")]
        cust = find_customer(customers, cid)
        if cust is None:
            raise KeyError("unknown customer: %s" % cid)
        order = new_order(
            order_id,
            cust,
            coupon=coupon or None,
            ship_country=country or None,
            placed_on=parse_date(when) if when else None,
        )
        for item in items.split(","):
            sku, qty = item.split(":")
            add_line(order, get_product(sku.strip()), int(qty))
        orders.append(order)
    return orders


def dump_orders(orders):
    rows = []
    for o in orders:
        items = ",".join("%s:%d" % (l.product.sku, l.qty) for l in o.lines)
        when = o.placed_on.isoformat() if o.placed_on else ""
        rows.append(";".join([o.order_id, o.customer.cid, items, o.coupon or "", o.ship_country, when]))
    return "\n".join(rows) + "\n"
