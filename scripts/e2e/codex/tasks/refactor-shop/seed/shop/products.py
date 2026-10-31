from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    price: Decimal
    weight_kg: Decimal
    category: str = "general"
    active: bool = True


def default_catalog():
    return [
        Product("P-100", "Notebook A5", Decimal("4.50"), Decimal("0.30"), "stationery"),
        Product("P-101", "Ballpoint pens (10)", Decimal("3.20"), Decimal("0.10"), "stationery"),
        Product("P-102", "Desk lamp", Decimal("24.90"), Decimal("1.20"), "home"),
        Product("P-103", "USB cable 1m", Decimal("6.99"), Decimal("0.08"), "electronics"),
        Product("P-104", "Wireless mouse", Decimal("18.75"), Decimal("0.12"), "electronics"),
        Product("P-105", "Mechanical keyboard", Decimal("89.00"), Decimal("1.10"), "electronics"),
        Product("P-106", "Monitor stand", Decimal("35.00"), Decimal("2.80"), "home"),
        Product("P-107", "Coffee beans 1kg", Decimal("14.20"), Decimal("1.05"), "food"),
        Product("P-108", "Tea sampler", Decimal("9.90"), Decimal("0.40"), "food"),
        Product("P-109", "Office chair", Decimal("129.00"), Decimal("9.50"), "furniture"),
        Product("P-110", "Whiteboard 90x60", Decimal("42.50"), Decimal("3.90"), "office"),
        Product("P-111", "E-book bundle", Decimal("12.00"), Decimal("0"), "digital"),
        Product("P-112", "Fax paper roll", Decimal("2.10"), Decimal("0.25"), "office", active=False),
    ]


_by_sku = {}


def get_product(sku):
    if not _by_sku:
        for p in default_catalog():
            _by_sku[p.sku] = p
    try:
        return _by_sku[sku]
    except KeyError:
        raise KeyError("unknown sku: %s" % sku)


def price_of(sku):
    return get_product(sku).price


def find_products(category):
    return [p for p in default_catalog() if p.category == category and p.active]


def search_products(term):
    term = term.lower()
    return [p for p in default_catalog() if term in p.name.lower() and p.active]


def legacy_price_lookup(sku):
    """Old price list lookup, kept from the spreadsheet import."""
    for p in default_catalog():
        if p.sku == sku:
            return p.price
    return None
