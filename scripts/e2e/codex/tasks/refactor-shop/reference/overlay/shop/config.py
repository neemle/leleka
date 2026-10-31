"""Business parameters of the shop: rates, thresholds and limits in one place."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Optional


def _rates(**values: str) -> Dict[str, Decimal]:
    return {key: Decimal(value) for key, value in values.items()}


@dataclass(frozen=True)
class Config:
    """Immutable set of pricing rules and limits; use dataclasses.replace to vary it."""

    home_country: str = "DE"
    default_tax_rate: Decimal = Decimal("0.19")
    region_tax_rates: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(FR="0.20", US="0.07", CH="0.081", SE="0.25")
    )
    free_shipping_threshold: Decimal = Decimal("100.00")
    shipping_flat: Decimal = Decimal("6.50")
    free_weight_kg: Decimal = Decimal("5")
    shipping_per_kg: Decimal = Decimal("1.20")
    international_surcharge: Decimal = Decimal("8.00")
    volume_min_qty: int = 10
    volume_rate: Decimal = Decimal("0.05")
    tier_rates: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(bronze="0", silver="0.03", gold="0.07", platinum="0.10")
    )
    coupon_percent: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(WELCOME10="0.10", SPRING15="0.15")
    )
    coupon_flat: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(SAVE5="5.00", BULK20="20.00")
    )
    coupon_flat_min_subtotal: Decimal = Decimal("50.00")
    tier_spend_thresholds: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(silver="500", gold="2000", platinum="5000")
    )
    loyalty_points_per_unit: int = 1
    loyalty_multipliers: Dict[str, Decimal] = field(
        default_factory=lambda: _rates(bronze="1", silver="1.25", gold="1.5", platinum="2")
    )
    loyalty_point_value: Decimal = Decimal("0.01")
    low_stock_threshold: int = 5
    invoice_due_days: int = 14
    return_window_days: int = 30
    restocking_fee_rate: Decimal = Decimal("0.10")
    max_line_qty: int = 100
    max_order_lines: int = 25
    aging_bucket_days: int = 30


DEFAULT_CONFIG = Config()


def resolve(config: Optional[Config]) -> Config:
    """Return the given config, or DEFAULT_CONFIG when it is None."""
    return DEFAULT_CONFIG if config is None else config
