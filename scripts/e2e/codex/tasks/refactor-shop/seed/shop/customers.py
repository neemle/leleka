from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional

TIER_SPEND = {
    "silver": Decimal("500"),
    "gold": Decimal("2000"),
    "platinum": Decimal("5000"),
}
TIER_ORDER = ["bronze", "silver", "gold", "platinum"]


@dataclass
class Cust:
    cid: str
    name: str
    email: str
    tier: str = "bronze"
    country: str = "DE"
    joined: Optional[date] = None
    tax_exempt: bool = False


def parse_joined(text):
    parts = text.strip().split("-")
    if len(parts) != 3:
        raise ValueError("bad join date: %r" % text)
    y, m, d = parts
    return date(int(y), int(m), int(d))


def load_customers(text):
    result = []
    for raw in text.strip().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        cid, name, email, tier, country, joined, exempt = [f.strip() for f in raw.split(",")]
        result.append(
            Cust(
                cid,
                name,
                email,
                tier or "bronze",
                country,
                parse_joined(joined) if joined else None,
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


def suggest_tier(total_spend):
    best = "bronze"
    for tier in TIER_ORDER[1:]:
        if total_spend >= TIER_SPEND[tier]:
            best = tier
    return best
