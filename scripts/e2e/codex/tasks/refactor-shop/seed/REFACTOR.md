# Refactoring plan

The shop code works and is covered by tests (`python3 -m unittest discover -s tests`),
but the price calculation is copied into several modules, rates and thresholds are
scattered over the code base, and there are four different date parsers. This file
describes the cleanup. Do the steps in order; after each one the test suite must still pass.

## Ground rules

* Behaviour does not change. Every number, every report line and all CLI output stay
  exactly as they are today. The existing tests are the reference.
* Only the standard library.
* The public functions listed under "Public API" keep their names and their positional
  arguments. Functions that depend on a rate or threshold get one extra keyword argument
  `config=None` (see step 2); `None` means `DEFAULT_CONFIG`.
* Remove imports that become unused.

## Steps

### 1. One pricing function: `shop/pricing.py`

Create `shop/pricing.py` with

```python
price_order(order, config=DEFAULT_CONFIG) -> PriceBreakdown
```

`PriceBreakdown` is a frozen dataclass with the `Decimal` fields `subtotal`, `discount`,
`tax`, `shipping`, `total`. It reproduces today's rules exactly (volume discount, tier
discount, coupon, tax with the exempt flag and the per-country rates, shipping with the
free-shipping threshold, weight fee and international surcharge), including the rounding.

Delete the duplicated calculations `orders.calc_total`, `discounts.compute_order_total`,
`tax.order_total_with_tax` and the inline calculation in `invoices.build_invoice`.
Every module that used to compute an order total (invoices, reports, loyalty, returns,
cart, analytics, export, notifications, shipping, tax, discounts) takes its numbers from
`price_order` and keeps no arithmetic for subtotal, discount, tax or shipping of its own.
`discounts.discount_for_order`, `tax.tax_for_order`, `shipping.shipping_cost` and friends
stay as thin wrappers.

### 2. One configuration object: `shop/config.py`

Create `shop/config.py` with a frozen dataclass `Config` and `DEFAULT_CONFIG = Config()`.
Fields and defaults (mapping fields use `field(default_factory=...)`):

| field | default |
| --- | --- |
| `home_country` | `"DE"` |
| `default_tax_rate` | `Decimal("0.19")` |
| `region_tax_rates` | `{"FR": 0.20, "US": 0.07, "CH": 0.081, "SE": 0.25}` as Decimal |
| `free_shipping_threshold` | `Decimal("100.00")` |
| `shipping_flat` | `Decimal("6.50")` |
| `free_weight_kg` | `Decimal("5")` |
| `shipping_per_kg` | `Decimal("1.20")` |
| `international_surcharge` | `Decimal("8.00")` |
| `volume_min_qty` | `10` |
| `volume_rate` | `Decimal("0.05")` |
| `tier_rates` | `{"bronze": 0, "silver": 0.03, "gold": 0.07, "platinum": 0.10}` as Decimal |
| `coupon_percent` | `{"WELCOME10": 0.10, "SPRING15": 0.15}` as Decimal |
| `coupon_flat` | `{"SAVE5": 5.00, "BULK20": 20.00}` as Decimal |
| `coupon_flat_min_subtotal` | `Decimal("50.00")` |
| `tier_spend_thresholds` | `{"silver": 500, "gold": 2000, "platinum": 5000}` as Decimal |
| `loyalty_points_per_unit` | `1` |
| `loyalty_multipliers` | `{"bronze": 1, "silver": 1.25, "gold": 1.5, "platinum": 2}` as Decimal |
| `loyalty_point_value` | `Decimal("0.01")` |
| `low_stock_threshold` | `5` |
| `invoice_due_days` | `14` |
| `return_window_days` | `30` |
| `restocking_fee_rate` | `Decimal("0.10")` |
| `max_line_qty` | `100` |
| `max_order_lines` | `25` |
| `aging_bucket_days` | `30` |

No module other than `shop/config.py` may define a module-level UPPER_CASE name whose value
contains a number (an int, a float or a `Decimal(...)`). Constants made of strings only
(`USAGE`, `CSV_HEADER`, `KNOWN_COUNTRIES`, ...) may stay, and the demo data in `shop/sample.py`
is exempt.

Every public function that depends on one of these values accepts a keyword argument `config`:

* discounts: `discount_for_order(order, config=None)`, `describe_discount(order, config=None)`
* tax: `rate_for(country, customer=None, config=None)`, `tax_for_order(order, config=None)`,
  `tax_breakdown(orders, config=None)`
* shipping: `shipping_cost(order, config=None)`, `is_free_shipping(order, config=None)`
* invoices: `build_invoice(order, issued=None, config=None)`
* reports: `sales_report(orders, config=None)`, `customer_report(customers, orders, config=None)`,
  `inventory_report(inv, catalog, config=None)`, `tax_summary(orders, config=None)`,
  `aging_report(invoices, today_text, config=None)`
* loyalty: `points_for_order(order, config=None)`, `redeem_value(points, config=None)`
* returns: `can_return(order, today, config=None)`, `refund_amount(order, sku, qty, config=None)`
* inventory: `low_stock(inv, threshold=None, config=None)` (an explicit `threshold` still wins)
* validation: `validate_order(order, config=None)`
* customers: `suggest_tier(total_spend, config=None)`
* notifications: `order_confirmation(order, config=None)`
* orders: `order_summary(order, config=None)`
* cart: `Cart.estimate(self, config=None)`
* analytics: `revenue_by_month(orders, config=None)`, `average_order_value(orders, config=None)`,
  `best_customers(orders, n=3, config=None)`
* export: `orders_to_csv(orders, config=None)`

### 3. Rename `Cust` to `Customer`

Rename the class `shop.customers.Cust` to `Customer` everywhere: code, tests and docs.
No alias named `Cust` stays behind. (Editing the tests is allowed for this rename only.)

### 4. Reports return text

`reports.sales_report`, `customer_report`, `inventory_report`, `tax_summary` and
`aging_report` currently print. They must build and return one `str` (lines joined with
`"\n"`, no trailing newline) and must not print anything. `shop/cli.py` does the printing;
the output of every CLI command stays byte for byte the same.

### 5. One date parser: `shop/dates.py`

Create `shop/dates.py` with `parse_date(text: str) -> date`. It replaces the four hand-written
parsers `customers.parse_joined`, `orders.parse_order_date`, `invoices.parse_due_date` and
`reports._to_date`, which are deleted. Surrounding whitespace is ignored; accepted formats:

* `YYYY-MM-DD` and `YYYY/MM/DD`
* `D.M.YYYY` and `D/M/YYYY` (day first, one or two digits for day and month)
* `Mon D, YYYY` with an English month abbreviation, e.g. `Mar 5, 2024` (case does not matter)

Anything else, and impossible dates such as `2024-02-30`, raise `ValueError`. Callers keep their
current behaviour (for example the aging report shows `n/a` for a date it cannot read). Afterwards
no module except `dates.py` parses dates by hand: no `strptime`, no `fromisoformat` and no
`date(...)` or `datetime(...)` constructor calls.

### 6. Remove dead code

These five functions are not used anywhere. Confirm that with grep, then delete them:
`products.legacy_price_lookup`, `inventory.dump_stock_csv`, `orders.old_order_summary`,
`shipping.estimate_zone_v1`, `util.slugify`.

### 7. Type hints and docstrings

Every public function (and public method) in `shop/pricing.py`, `shop/config.py` and
`shop/dates.py` gets type hints for all arguments and the return value, and a docstring.
Public classes in those modules get a docstring as well.

### 8. Documentation

Update `docs/ARCHITECTURE.md` so it describes the new layout: `pricing.py`, `config.py` and
`dates.py`, the thin wrappers, reports returning text and `cli.py` printing. It must no longer
mention any of the removed functions, constants or the old class name.

## Public API that must keep working

customers: `Customer` (was `Cust`), `load_customers`, `find_customer`, `customers_by_tier`,
`years_as_customer`, `is_valid_email`, `suggest_tier`; products: `Product`, `get_product`,
`price_of`, `find_products`, `search_products`, `default_catalog`; inventory: `Inventory`,
`OutOfStock`, `low_stock`, `reserve_order`; orders: `Order`, `OrderLine`, `new_order`, `add_line`,
`remove_line`, `order_weight`, `order_summary`; discounts, tax, shipping, invoices, reports,
loyalty, returns, validation, notifications, cart, analytics, export: every function mentioned
in step 2 plus `invoice_number`, `format_invoice`, `is_overdue`, `ensure_valid`,
`low_stock_alert`, `orders_between`, `top_products`, `repeat_customer_ids`, `column_sums`;
storage: `parse_orders`, `dump_orders`; currency: `money`, `fmt_money`, `fmt_pct`;
`shop.sample.load_demo` and `shop.cli.main`.
