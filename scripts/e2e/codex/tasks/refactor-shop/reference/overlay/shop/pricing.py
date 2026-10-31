"""Order pricing: the one place where subtotal, discount, tax, shipping and total are computed."""

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Optional, Tuple

from .config import DEFAULT_CONFIG, Config, resolve
from .currency import money

if TYPE_CHECKING:
    from .orders import Order


@dataclass(frozen=True)
class PriceBreakdown:
    """The amounts of a priced order, rounded to cents."""

    subtotal: Decimal
    discount: Decimal
    tax: Decimal
    shipping: Decimal
    total: Decimal


def tax_rate_for(country: str, tax_exempt: bool, config: Optional[Config] = None) -> Decimal:
    """Tax rate for a shipping country; tax-exempt customers pay none."""
    cfg = resolve(config)
    if tax_exempt:
        return Decimal("0")
    return cfg.region_tax_rates.get(country, cfg.default_tax_rate)


def _subtotal(order: "Order") -> Decimal:
    return sum((line.product.price * line.qty for line in order.lines), Decimal("0"))


def discount_parts(order: "Order", config: Optional[Config] = None) -> Tuple[Decimal, Decimal, Decimal]:
    """Volume, tier and coupon discount of an order, applied in that order."""
    cfg = resolve(config)
    subtotal = _subtotal(order)
    volume = Decimal("0")
    for line in order.lines:
        if line.qty >= cfg.volume_min_qty:
            volume += money(line.product.price * line.qty * cfg.volume_rate)
    after_volume = subtotal - volume
    tier = money(after_volume * cfg.tier_rates.get(order.customer.tier, Decimal("0")))
    base = after_volume - tier
    code = (order.coupon or "").upper()
    coupon = Decimal("0")
    if code in cfg.coupon_percent:
        coupon = money(base * cfg.coupon_percent[code])
    elif code in cfg.coupon_flat and subtotal >= cfg.coupon_flat_min_subtotal:
        coupon = min(cfg.coupon_flat[code], base)
    return volume, tier, coupon


def _shipping(order: "Order", net: Decimal, cfg: Config) -> Decimal:
    if not order.lines or net >= cfg.free_shipping_threshold:
        return Decimal("0")
    cost = cfg.shipping_flat
    weight = sum((line.product.weight_kg * line.qty for line in order.lines), Decimal("0"))
    if weight > cfg.free_weight_kg:
        cost += money((weight - cfg.free_weight_kg) * cfg.shipping_per_kg)
    if order.ship_country != cfg.home_country:
        cost += cfg.international_surcharge
    return cost


def price_order(order: "Order", config: Optional[Config] = DEFAULT_CONFIG) -> PriceBreakdown:
    """Price an order with the given rules (DEFAULT_CONFIG when config is None)."""
    cfg = resolve(config)
    subtotal = _subtotal(order)
    discount = sum(discount_parts(order, cfg), Decimal("0"))
    net = subtotal - discount
    tax = money(net * tax_rate_for(order.ship_country, order.customer.tax_exempt, cfg))
    shipping = _shipping(order, net, cfg)
    return PriceBreakdown(
        subtotal=money(subtotal),
        discount=money(discount),
        tax=tax,
        shipping=money(shipping),
        total=money(net + tax + shipping),
    )
