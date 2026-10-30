# Architecture

The shop is a small order-processing library with a command line front end.
Everything lives in the `shop/` package and uses only the standard library.
Money is always `decimal.Decimal`, rounded half-up to cents by `currency.money`.

## Data model

* `customers.py` defines the `Cust` dataclass (id, name, e-mail, tier, country,
  join date, tax-exempt flag), the CSV loader `load_customers` and the join date
  parser `parse_joined`.
* `products.py` holds the immutable `Product` and the built-in catalog.
  `legacy_price_lookup` is the old price list lookup from the spreadsheet import.
* `orders.py` defines `Order` and `OrderLine` and the helpers to build them
  (`new_order`, `add_line`, `remove_line`). `parse_order_date` reads the order
  dates of the import files.
* `inventory.py` tracks stock and reservations. `dump_stock_csv` writes the stock
  table for the warehouse.

## Pricing

Pricing is spread over four modules, each with its own constants:

* `discounts.py`: volume discount (`VOLUME_DISCOUNT_RATE`), tier discount
  (`TIER_RATES`) and coupons. `compute_order_total` returns the net total.
* `tax.py`: `TAX_RATE` and the per-country `REGION_RATES`. `order_total_with_tax`
  returns net plus tax.
* `shipping.py`: `FREE_SHIPPING_THRESHOLD`, flat fee, per-kg fee and the
  international surcharge. `estimate_zone_v1` is the zone lookup that was used
  before the surcharge existed.
* `orders.py`: `calc_total` returns the grand total (net + tax + shipping) and is
  what the reports and notifications use.

`invoices.build_invoice` repeats the whole calculation inline because it needs
every intermediate amount. `parse_due_date` reads the due dates of invoices.

## Services

* `loyalty.py`: points for an order (`LOYALTY_POINTS_PER_UNIT`, tier multipliers).
* `returns.py`: return window and refunds (`RETURN_WINDOW_DAYS`,
  `RESTOCKING_FEE_RATE`).
* `validation.py`: order checks (`MAX_LINE_QTY`, `MAX_ORDER_LINES`).
* `notifications.py`: confirmation and low-stock messages.
* `cart.py`, `analytics.py`, `export.py`: quote basket, revenue statistics and CSV
  export. They call the pricing functions above.
* `storage.py`: reads and writes the order text format.
* `util.py`: small string helpers; `slugify` is used by the old web export.

## Reports and command line

`reports.py` contains the printing reports (`sales_report`, `customer_report`,
`inventory_report`, `tax_summary`, `aging_report`); they write to stdout
themselves. `_to_date` parses the date argument of the aging report.
`cli.py` dispatches the sub commands of `python -m shop.cli` and `sample.py`
provides the demo data set.

## Tests

`python3 -m unittest discover -s tests` runs the whole suite. The tests pin the
numbers of the demo data, so any change to the pricing rules shows up there.
