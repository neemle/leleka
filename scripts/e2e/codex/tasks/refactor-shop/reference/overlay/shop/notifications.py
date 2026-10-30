from .config import resolve
from .currency import fmt_money
from .pricing import price_order
from .products import get_product
from .util import join_nonempty


def order_confirmation(order, config=None):
    total = price_order(order, resolve(config)).total
    lines = ["Dear %s," % order.customer.name, "", "thank you for your order %s." % order.order_id]
    for line in order.lines:
        lines.append("  %dx %s" % (line.qty, line.product.name))
    lines.append("Total: %s EUR" % fmt_money(total))
    if order.coupon:
        lines.append("Coupon applied: %s" % order.coupon.upper())
    return "\n".join(lines)


def low_stock_alert(skus):
    if not skus:
        return ""
    names = [get_product(s).name for s in skus]
    return join_nonempty(["Low stock", ", ".join(names)], sep=": ")
