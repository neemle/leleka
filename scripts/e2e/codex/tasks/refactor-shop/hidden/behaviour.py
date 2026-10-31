"""Hidden behaviour checks for refactor-shop.

Usage: python3 behaviour.py WORKSPACE   (WORKSPACE is a private copy; it is put on sys.path)
Prints one "PASS name" or "FAIL name :: detail" line per check.
"""

import contextlib
import dataclasses
import io
import random
import sys
import traceback
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

sys.path.insert(0, sys.argv[1])
sys.dont_write_bytecode = True

D = Decimal

EXPECTED_DEFAULTS = {
    "home_country": "DE",
    "default_tax_rate": D("0.19"),
    "region_tax_rates": {"FR": D("0.20"), "US": D("0.07"), "CH": D("0.081"), "SE": D("0.25")},
    "free_shipping_threshold": D("100.00"),
    "shipping_flat": D("6.50"),
    "free_weight_kg": D("5"),
    "shipping_per_kg": D("1.20"),
    "international_surcharge": D("8.00"),
    "volume_min_qty": 10,
    "volume_rate": D("0.05"),
    "tier_rates": {"bronze": D("0"), "silver": D("0.03"), "gold": D("0.07"), "platinum": D("0.10")},
    "coupon_percent": {"WELCOME10": D("0.10"), "SPRING15": D("0.15")},
    "coupon_flat": {"SAVE5": D("5.00"), "BULK20": D("20.00")},
    "coupon_flat_min_subtotal": D("50.00"),
    "tier_spend_thresholds": {"silver": D("500"), "gold": D("2000"), "platinum": D("5000")},
    "loyalty_points_per_unit": 1,
    "loyalty_multipliers": {"bronze": D("1"), "silver": D("1.25"), "gold": D("1.5"), "platinum": D("2")},
    "loyalty_point_value": D("0.01"),
    "low_stock_threshold": 5,
    "invoice_due_days": 14,
    "return_window_days": 30,
    "restocking_fee_rate": D("0.10"),
    "max_line_qty": 100,
    "max_order_lines": 25,
    "aging_bucket_days": 30,
}

DEMO_PRICES = [
    ("143.00", "25.57", "22.31", "0.00", "139.74"),
    ("70.77", "2.12", "13.73", "14.50", "96.88"),
    ("129.00", "5.00", "8.68", "0.00", "132.68"),
    ("76.60", "7.66", "13.10", "14.50", "96.54"),
    ("197.50", "25.93", "0.00", "0.00", "171.57"),
    ("76.00", "3.20", "18.20", "14.50", "105.50"),
    ("18.75", "1.31", "3.31", "6.50", "27.25"),
    ("15.99", "0.00", "1.12", "14.50", "31.61"),
]

SKUS = ["P-100", "P-101", "P-102", "P-103", "P-104", "P-105", "P-106", "P-107", "P-108", "P-109", "P-110", "P-111"]
TIERS = ["bronze", "silver", "gold", "platinum"]
COUNTRIES = ["DE", "FR", "US", "CH", "SE", "BR", "CZ"]
COUPONS = [None, None, "WELCOME10", "SAVE5", "BULK20", "spring15", "BOGUS7"]


def q2(x):
    return x.quantize(D("0.01"), rounding=ROUND_HALF_UP)


def oracle(order, cfg):
    """Independent statement of the pricing rules."""
    sub = sum((l.product.price * l.qty for l in order.lines), D("0"))
    weight = sum((l.product.weight_kg * l.qty for l in order.lines), D("0"))
    vol = sum((q2(l.product.price * l.qty * cfg.volume_rate) for l in order.lines if l.qty >= cfg.volume_min_qty), D("0"))
    tier = q2((sub - vol) * cfg.tier_rates.get(order.customer.tier, D("0")))
    base = sub - vol - tier
    code = (order.coupon or "").upper()
    coupon = D("0")
    if code in cfg.coupon_percent:
        coupon = q2(base * cfg.coupon_percent[code])
    elif code in cfg.coupon_flat and sub >= cfg.coupon_flat_min_subtotal:
        coupon = min(cfg.coupon_flat[code], base)
    discount = vol + tier + coupon
    net = sub - discount
    rate = D("0") if order.customer.tax_exempt else cfg.region_tax_rates.get(order.ship_country, cfg.default_tax_rate)
    tax = q2(net * rate)
    ship = D("0")
    if order.lines and net < cfg.free_shipping_threshold:
        ship = cfg.shipping_flat
        if weight > cfg.free_weight_kg:
            ship += q2((weight - cfg.free_weight_kg) * cfg.shipping_per_kg)
        if order.ship_country != cfg.home_country:
            ship += cfg.international_surcharge
    return (sub, discount, tax, ship, net + tax + ship)


def make_order(rng, idx=0):
    from shop.customers import Customer
    from shop.orders import add_line, new_order
    from shop.products import get_product

    cust = Customer("h%d" % idx, "Hidden %d" % idx, "h@example.org", rng.choice(TIERS), rng.choice(COUNTRIES),
                    date(2021, 5, 17), rng.random() < 0.15)
    order = new_order("H-%03d" % idx, cust, coupon=rng.choice(COUPONS), ship_country=rng.choice(COUNTRIES),
                      placed_on=date(2024, 5, 1 + idx % 27))
    for sku in rng.sample(SKUS, rng.randint(1, 4)):
        add_line(order, get_product(sku), rng.randint(1, 14))
    return order


def random_config(rng):
    from shop.config import DEFAULT_CONFIG

    return dataclasses.replace(
        DEFAULT_CONFIG,
        home_country=rng.choice(["DE", "FR", "US"]),
        default_tax_rate=rng.choice([D("0.10"), D("0.19"), D("0.23")]),
        region_tax_rates={"FR": D("0.055"), "US": D("0.0825"), "SE": D("0.12")},
        free_shipping_threshold=rng.choice([D("20"), D("60"), D("100"), D("250")]),
        shipping_flat=rng.choice([D("3.99"), D("6.50"), D("12")]),
        free_weight_kg=rng.choice([D("1"), D("5"), D("20")]),
        shipping_per_kg=rng.choice([D("0.35"), D("1.20"), D("2.5")]),
        international_surcharge=rng.choice([D("0"), D("8.00"), D("15.25")]),
        volume_min_qty=rng.choice([3, 5, 10]),
        volume_rate=rng.choice([D("0.02"), D("0.05"), D("0.125")]),
        tier_rates={"bronze": D("0.01"), "silver": D("0.04"), "gold": D("0.08"), "platinum": D("0.15")},
        coupon_percent={"WELCOME10": D("0.20"), "SPRING15": D("0.15")},
        coupon_flat={"SAVE5": D("9.99"), "BULK20": D("35")},
        coupon_flat_min_subtotal=rng.choice([D("30"), D("50"), D("120")]),
    )


def demo():
    from shop.sample import load_demo

    return load_demo()


# ----------------------------------------------------------------------------------------------- checks


def check_config_defaults():
    from shop.config import DEFAULT_CONFIG, Config

    assert isinstance(DEFAULT_CONFIG, Config), "DEFAULT_CONFIG is not a Config"
    assert Config() == DEFAULT_CONFIG, "Config() != DEFAULT_CONFIG"
    assert dataclasses.is_dataclass(Config), "Config is not a dataclass"
    names = {f.name for f in dataclasses.fields(Config)}
    missing = set(EXPECTED_DEFAULTS) - names
    assert not missing, "missing fields: %s" % sorted(missing)
    for key, want in EXPECTED_DEFAULTS.items():
        got = getattr(DEFAULT_CONFIG, key)
        assert got == want, "%s: %r != %r" % (key, got, want)
        if isinstance(want, Decimal):
            assert isinstance(got, Decimal), "%s is %s, not Decimal" % (key, type(got).__name__)
    try:
        DEFAULT_CONFIG.shipping_flat = D("1")
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("Config is not frozen")
    other = dataclasses.replace(DEFAULT_CONFIG, shipping_flat=D("1"))
    assert other.shipping_flat == D("1") and DEFAULT_CONFIG.shipping_flat == D("6.50")


def check_price_order_demo():
    from shop.config import DEFAULT_CONFIG
    from shop.pricing import PriceBreakdown, price_order

    _c, orders, _inv = demo()
    for order, want in zip(orders, DEMO_PRICES):
        for cfg_args in ((), (DEFAULT_CONFIG,)):
            p = price_order(order, *cfg_args)
            assert isinstance(p, PriceBreakdown), "not a PriceBreakdown"
            got = (p.subtotal, p.discount, p.tax, p.shipping, p.total)
            assert all(isinstance(v, Decimal) for v in got), "amounts are not all Decimal"
            assert got == tuple(D(v) for v in want), "%s: %s != %s" % (order.order_id, got, want)
    try:
        p.total = D("1")
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("PriceBreakdown is not frozen")
    assert [f.name for f in dataclasses.fields(PriceBreakdown)] == ["subtotal", "discount", "tax", "shipping", "total"]


def check_price_order_empty_and_edges():
    from helpers_h import order_with
    from shop.pricing import price_order

    p = price_order(order_with([]))
    assert (p.subtotal, p.discount, p.tax, p.shipping, p.total) == (D(0), D(0), D(0), D(0), D(0)), p
    p = price_order(order_with([("P-101", 5), ("P-111", 7)]))  # exactly 100.00 net: free shipping
    assert p.shipping == D(0) and p.total == D("119.00"), p
    p = price_order(order_with([("P-101", 4), ("P-111", 7)]))
    assert p.shipping == D("6.50") and p.tax == D("18.39"), p
    p = price_order(order_with([("P-106", 2)], country="US", exempt=True))
    assert p.tax == D(0) and p.shipping == D("15.22"), p


def check_price_order_random_configs():
    from shop.config import DEFAULT_CONFIG
    from shop.pricing import price_order

    rng = random.Random(20241030)
    for i in range(400):
        order = make_order(rng, i)
        cfg = DEFAULT_CONFIG if i % 4 == 0 else random_config(rng)
        p = price_order(order, cfg)
        got = (p.subtotal, p.discount, p.tax, p.shipping, p.total)
        want = oracle(order, cfg)
        assert got == want, "order %d (%s %s %s): %s != %s" % (i, order.customer.tier, order.ship_country, order.coupon, got, want)


def check_wrappers_follow_config():
    from shop.config import DEFAULT_CONFIG
    from shop.discounts import describe_discount, discount_for_order
    from shop.shipping import is_free_shipping, shipping_cost
    from shop.tax import rate_for, tax_breakdown, tax_for_order

    rng = random.Random(99)
    _c, orders, _inv = demo()
    for i in range(60):
        order = make_order(rng, i)
        cfg = random_config(rng)
        want = oracle(order, cfg)
        assert discount_for_order(order, config=cfg) == want[1], "discount_for_order"
        assert tax_for_order(order, config=cfg) == want[2], "tax_for_order"
        assert shipping_cost(order, config=cfg) == want[3], "shipping_cost"
        assert is_free_shipping(order, config=cfg) == (want[0] - want[1] >= cfg.free_shipping_threshold), "is_free_shipping"
        assert isinstance(describe_discount(order, config=cfg), str)
    cfg = dataclasses.replace(DEFAULT_CONFIG, default_tax_rate=D("0.5"), region_tax_rates={"US": D("0.01")})
    assert rate_for("DE", config=cfg) == D("0.5") and rate_for("US", config=cfg) == D("0.01")
    assert rate_for("US", orders[4].customer, config=cfg) == D(0)
    sums = tax_breakdown(orders, config=cfg)
    assert sums["US"] == sum((oracle(o, cfg)[2] for o in orders if o.ship_country == "US"), D(0)), sums
    cfg2 = dataclasses.replace(cfg, volume_rate=D("0.5"), volume_min_qty=2)
    assert describe_discount(orders[5], config=cfg2).startswith("volume "), describe_discount(orders[5], config=cfg2)


def check_invoice_uses_config():
    import dataclasses as dc
    from shop.config import DEFAULT_CONFIG
    from shop.invoices import build_invoice

    rng = random.Random(5)
    for i in range(40):
        order = make_order(rng, i)
        cfg = dc.replace(random_config(rng), invoice_due_days=rng.choice([7, 30, 45]))
        inv = build_invoice(order, config=cfg)
        want = oracle(order, cfg)
        assert (inv.subtotal, inv.discount, inv.tax, inv.shipping, inv.total) == want, "invoice amounts"
        issued = order.placed_on
        assert inv.issued == issued.isoformat()
        delta = (datetime.strptime(inv.due, "%Y-%m-%d").date() - issued).days
        assert delta == cfg.invoice_due_days, "due after %d days, wanted %d" % (delta, cfg.invoice_due_days)
    order = make_order(rng, 3)
    assert build_invoice(order).total == oracle(order, DEFAULT_CONFIG)[4]


def check_services_use_config():
    from helpers_h import order_with
    from shop.config import DEFAULT_CONFIG
    from shop.customers import suggest_tier
    from shop.inventory import Inventory, low_stock
    from shop.loyalty import points_for_order, redeem_value
    from shop.returns import can_return, refund_amount
    from shop.validation import validate_order

    cfg = dataclasses.replace(
        DEFAULT_CONFIG,
        loyalty_points_per_unit=3,
        loyalty_multipliers={"bronze": D("2"), "gold": D("4")},
        loyalty_point_value=D("0.05"),
        low_stock_threshold=20,
        return_window_days=10,
        restocking_fee_rate=D("0.50"),
        max_line_qty=5,
        max_order_lines=1,
        tier_spend_thresholds={"silver": D("10"), "gold": D("20"), "platinum": D("30")},
    )
    order = order_with([("P-102", 2)])  # 49.80 net, bronze
    assert points_for_order(order, config=cfg) == int(D("49.80") * 3 * 2) == 298
    assert points_for_order(order) == 49
    assert redeem_value(100, config=cfg) == D("5.00") and redeem_value(100) == D("1.00")
    inv = Inventory({"P-100": 20, "P-101": 21})
    assert low_stock(inv, config=cfg) == ["P-100"] and low_stock(inv) == []
    assert low_stock(inv, 100, config=cfg) == ["P-100", "P-101"], "explicit threshold must win"
    assert can_return(order, date(2024, 3, 11), config=cfg) and not can_return(order, date(2024, 3, 12), config=cfg)
    assert can_return(order, date(2024, 3, 12))
    one = order_with([("P-104", 1)])  # net 18.75, tax 3.5625 -> 3.56; base 22.31
    assert refund_amount(one, "P-104", 1) == D("20.08"), refund_amount(one, "P-104", 1)
    assert refund_amount(one, "P-104", 1, config=cfg) == D("11.15"), refund_amount(one, "P-104", 1, config=cfg)
    big = order_with([("P-100", 6), ("P-101", 1)])
    assert validate_order(big) == []
    assert validate_order(big, config=cfg) == ["too many lines: 2", "P-100: quantity 6 exceeds 5"], validate_order(big, config=cfg)
    assert suggest_tier(D("25"), config=cfg) == "gold" and suggest_tier(D("25")) == "bronze"


def check_other_modules_use_config():
    from shop.analytics import average_order_value, best_customers, revenue_by_month
    from shop.cart import Cart
    from shop.config import DEFAULT_CONFIG
    from shop.export import orders_to_csv
    from shop.notifications import order_confirmation
    from shop.orders import order_summary

    _c, orders, _inv = demo()
    cfg = dataclasses.replace(DEFAULT_CONFIG, default_tax_rate=D("0.40"), free_shipping_threshold=D("1000"))
    totals = [oracle(o, cfg)[4] for o in orders]
    assert revenue_by_month(orders, config=cfg) == {"2024-03": sum(totals, D(0))}
    assert average_order_value(orders, config=cfg) == q2(sum(totals, D(0)) / len(totals))
    top = best_customers(orders, 1, config=cfg)[0]
    spend = {}
    for o in orders:
        w = oracle(o, cfg)
        spend[o.customer.cid] = spend.get(o.customer.cid, D(0)) + w[0] - w[1] + w[2]
    assert top == sorted(spend.items(), key=lambda kv: (-kv[1], kv[0]))[0], top
    row = orders_to_csv(orders[:1], config=cfg).splitlines()[1].split(",")
    assert row[-1] == str(q2(totals[0])) and row[-2] == str(q2(oracle(orders[0], cfg)[3])), row
    assert str(q2(totals[1])) in order_summary(orders[1], config=cfg)
    assert str(q2(totals[2])) in order_confirmation(orders[2], config=cfg)
    cart = Cart(orders[3].customer, coupon="SPRING15")
    cart.add("P-107", 4)
    cart.add("P-105", 1)
    est = cart.estimate(config=cfg)
    want = oracle(cart.to_order("X"), cfg)
    assert (est["tax"], est["shipping"], est["total"]) == (want[2], want[3], want[4]), est
    assert est["net"] == want[0] - want[1]


def _silent(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def check_reports_return_text():
    from shop import reports
    from shop.config import DEFAULT_CONFIG
    from shop.invoices import build_invoice
    from shop.products import default_catalog

    customers, orders, inv = demo()
    invoices = [build_invoice(o) for o in orders]
    calls = [
        ("sales_report", (orders,)),
        ("customer_report", (customers, orders)),
        ("inventory_report", (inv, default_catalog())),
        ("tax_summary", (orders,)),
        ("aging_report", (invoices, "2024-04-10")),
    ]
    for name, args in calls:
        text, printed = _silent(getattr(reports, name), *args)
        assert isinstance(text, str), "%s returned %s" % (name, type(text).__name__)
        assert printed == "", "%s printed %r" % (name, printed[:40])
        assert text and not text.endswith("\n"), "%s: bad trailing newline" % name
        again, _ = _silent(getattr(reports, name), *args, config=DEFAULT_CONFIG)
        assert again == text, "%s differs with explicit default config" % name
    assert reports.sales_report(orders).splitlines()[0] == "SALES REPORT"
    cfg = dataclasses.replace(DEFAULT_CONFIG, default_tax_rate=D("0.30"), region_tax_rates={})
    totals = sum((oracle(o, cfg)[4] for o in orders), D(0))
    last = reports.sales_report(orders, config=cfg).splitlines()
    assert last[-2].split()[-1] == "{:,.2f}".format(totals), last[-2]
    tax_lines = reports.tax_summary(orders, config=cfg).splitlines()
    assert tax_lines[-1].split()[-1] == "{:,.2f}".format(sum((oracle(o, cfg)[2] for o in orders), D(0))), tax_lines[-1]
    cfg7 = dataclasses.replace(DEFAULT_CONFIG, aging_bucket_days=5, low_stock_threshold=500, tier_spend_thresholds={"silver": D(1), "gold": D(2), "platinum": D(3)})
    aging = reports.aging_report(invoices, "2024-04-10", config=cfg7).splitlines()
    assert aging[2].endswith("over 5 days"), aging[2]
    low = reports.inventory_report(inv, default_catalog(), config=cfg7)
    assert low.count(" LOW") >= 10, "inventory_report ignores low_stock_threshold"
    assert "suggest platinum" in reports.customer_report(customers, orders, config=cfg7)


def check_cli_prints_reports():
    from shop.cli import main

    for argv in (["report", "sales"], ["report", "tax"], ["report", "customers"], ["report", "inventory"],
                 ["report", "aging", "2024-04-10"]):
        code, out = _silent(main, argv)
        assert code == 0 and out.endswith("\n") and not out.endswith("\n\n"), argv
        assert out.count("\n") >= 5, argv


def check_parse_date():
    from shop.dates import parse_date

    good = {
        "2024-03-05": date(2024, 3, 5),
        " 2024-03-05\n": date(2024, 3, 5),
        "2024/03/05": date(2024, 3, 5),
        "05.03.2024": date(2024, 3, 5),
        "5.3.2024": date(2024, 3, 5),
        "05/03/2024": date(2024, 3, 5),
        "7/12/2023": date(2023, 12, 7),
        "Mar 5, 2024": date(2024, 3, 5),
        "mar 5, 2024": date(2024, 3, 5),
        "Dec 24, 2023": date(2023, 12, 24),
        "29.02.2024": date(2024, 2, 29),
        "2024-02-29": date(2024, 2, 29),
        "31/12/1999": date(1999, 12, 31),
    }
    for text, want in good.items():
        got = parse_date(text)
        assert type(got) is date and got == want, "%r -> %r, wanted %r" % (text, got, want)
    for bad in ["", "yesterday", "2024-02-30", "31.04.2024", "2024-13-01", "Foo 5, 2024", "20240305", "2024-03", "29.02.2023"]:
        try:
            got = parse_date(bad)
        except ValueError:
            continue
        raise AssertionError("%r parsed as %r instead of raising ValueError" % (bad, got))


def check_customer_class_and_dates_in_loaders():
    import shop.customers as customers_mod
    from shop.customers import Customer, load_customers
    from shop.storage import parse_orders

    assert not hasattr(customers_mod, "Cust"), "Cust still exists"
    assert dataclasses.is_dataclass(Customer)
    assert [f.name for f in dataclasses.fields(Customer)] == ["cid", "name", "email", "tier", "country", "joined", "tax_exempt"]
    cs = load_customers("c1, A, a@example.org, gold, DE, 2020-02-29, 0\nc2, B, b@example.org, , FR, , 1")
    assert cs[0].joined == date(2020, 2, 29) and cs[1].joined is None and cs[1].tax_exempt and cs[1].tier == "bronze"
    os_ = parse_orders("O-1; c1; P-100:1; ; DE; 5.3.2024\nO-2; c2; P-100:1; ; DE; 2024/03/05", cs)
    assert os_[0].placed_on == os_[1].placed_on == date(2024, 3, 5), os_


CHECKS = [
    check_config_defaults,
    check_price_order_demo,
    check_price_order_empty_and_edges,
    check_price_order_random_configs,
    check_wrappers_follow_config,
    check_invoice_uses_config,
    check_services_use_config,
    check_other_modules_use_config,
    check_reports_return_text,
    check_cli_prints_reports,
    check_parse_date,
    check_customer_class_and_dates_in_loaders,
]


def main():
    for fn in CHECKS:
        name = fn.__name__[len("check_"):]
        try:
            fn()
            print("PASS %s" % name)
        except AssertionError as exc:
            print("FAIL %s :: %s" % (name, " ".join(str(exc).split())[:300]))
        except Exception as exc:  # noqa: BLE001 - report any crash as a failed check
            tb = traceback.extract_tb(exc.__traceback__)[-1]
            print("FAIL %s :: %s: %s (%s:%d)" % (name, type(exc).__name__, " ".join(str(exc).split())[:200], tb.filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1], tb.lineno))
    return 0


if __name__ == "__main__":
    sys.exit(main())
