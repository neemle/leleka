import contextlib
import io
from datetime import date

from shop.cli import main
from shop.customers import Customer
from shop.orders import add_line, new_order
from shop.products import get_product


def customer(cid="c900", tier="bronze", country="DE", exempt=False):
    return Customer(cid, "Test " + cid, cid + "@example.org", tier, country, date(2020, 1, 1), exempt)


def order_with(items, tier="bronze", country="DE", coupon=None, exempt=False, order_id="T-1", placed_on=date(2024, 3, 1)):
    order = new_order(
        order_id,
        customer(tier=tier, country=country, exempt=exempt),
        coupon=coupon,
        ship_country=country,
        placed_on=placed_on,
    )
    for sku, qty in items:
        add_line(order, get_product(sku), qty)
    return order


def run_cli(*argv):
    """Run the command line tool, return (exit code, stdout)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(list(argv))
    return code, buf.getvalue()


def render(fn, *args, **kwargs):
    """Text produced by a report function, whether it returns it or prints it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    text = result if isinstance(result, str) else buf.getvalue()
    return text.rstrip("\n")
