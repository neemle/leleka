from dataclasses import dataclass
from datetime import date
from typing import Optional

from .config import resolve
from .dates import parse_date

TIER_ORDER = ["bronze", "silver", "gold", "platinum"]


@dataclass
class Customer:
    cid: str
    name: str
    email: str
    tier: str = "bronze"
    country: str = "DE"
    joined: Optional[date] = None
    tax_exempt: bool = False


def load_customers(text):
    result = []
    for raw in text.strip().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        cid, name, email, tier, country, joined, exempt = [f.strip() for f in raw.split(",")]
        result.append(
            Customer(
                cid,
                name,
                email,
                tier or "bronze",
                country,
                parse_date(joined) if joined else None,
                exempt == "1",
            )
        )
    return result


def find_customer(customers, cid):
    for c in customers:
        if c.cid == cid:
            return c
    return None


def customers_by_tier(customers):
    groups = {}
    for c in customers:
        groups.setdefault(c.tier, []).append(c)
    return groups


def years_as_customer(cust, today):
    if cust.joined is None:
        return 0
    years = today.year - cust.joined.year
    if (today.month, today.day) < (cust.joined.month, cust.joined.day):
        years -= 1
    return max(years, 0)


def is_valid_email(addr):
    if addr.count("@") != 1:
        return False
    local, domain = addr.split("@")
    return bool(local) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


def suggest_tier(total_spend, config=None):
    thresholds = resolve(config).tier_spend_thresholds
    best = "bronze"
    for tier in TIER_ORDER[1:]:
        if total_spend >= thresholds[tier]:
            best = tier
    return best
