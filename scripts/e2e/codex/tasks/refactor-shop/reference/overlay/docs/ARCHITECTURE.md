# Architecture

The shop is a small order-processing library with a command line front end.
Everything lives in the `shop/` package and uses only the standard library.
Money is always `decimal.Decimal`, rounded half-up to cents by `currency.money`.

## Core modules

* `config.py` defines the frozen `Config` dataclass and `DEFAULT_CONFIG`. Every
  rate, threshold and limit of the shop (tax rates, shipping fees, discount
  rules, loyalty, returns, validation limits) is a field of `Config`; no other
  module defines such constants. Functions that depend on them take an optional
  `config` keyword argument.
* `pricing.py` contains `price_order(order, config)`, the only place where a
  subtotal, discount, tax, shipping cost and total are computed. It returns a
  frozen `PriceBreakdown`. `discounts.py`, `tax.py` and `shipping.py` are thin
  wrappers around it that keep the old per-topic entry points.
* `dates.py` contains `parse_date`, the single parser for all date formats the
  shop reads (ISO, slash, dotted day-first and `Mon D, YYYY`).

## Data model

* `customers.py` defines the `Customer` dataclass (id, name, e-mail, tier,
  country, join date, tax-exempt flag) and the CSV loader `load_customers`.
* `products.py` holds the immutable `Product` and the built-in catalog.
* `orders.py` defines `Order` and `OrderLine` and the helpers to build them
  (`new_order`, `add_line`, `remove_line`).
* `inventory.py` tracks stock and reservations.
* `storage.py` reads and writes the order text format.

## Services

* `invoices.py`: invoice records built from `price_order`, text formatting and
  the overdue check.
* `loyalty.py`, `returns.py`, `validation.py`, `notifications.py`: points,
  refunds, order checks and customer messages.
* `cart.py`, `analytics.py`, `export.py`: quote basket, revenue statistics and CSV
  export; all of them price orders through `pricing.py`.
* `util.py`: small string helpers.

## Reports and command line

The functions in `reports.py` (`sales_report`, `customer_report`,
`inventory_report`, `tax_summary`, `aging_report`) build and return a string and
never print. `cli.py` dispatches the sub commands of `python -m shop.cli` and is
the only module that writes to stdout; `sample.py` provides the demo data set.

## Tests

`python3 -m unittest discover -s tests` runs the whole suite. The tests pin the
numbers of the demo data, so any change to the pricing rules shows up there.
