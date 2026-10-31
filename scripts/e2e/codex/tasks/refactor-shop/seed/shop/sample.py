"""Demo data used by the command line tool and by the tests."""

from .customers import load_customers
from .inventory import Inventory
from .storage import parse_orders

CUSTOMERS_CSV = """
# cid, name, email, tier, country, joined, tax exempt
c001, Anna Becker, anna@example.org, gold, DE, 2019-03-14, 0
c002, Luc Martin, luc@example.fr, silver, FR, 2021-07-02, 0
c003, Joe Smith, joe@example.com, bronze, US, 2023-01-20, 0
c004, Mira Novak, mira@example.cz, platinum, CZ, 2018-11-30, 0
c005, Acme GmbH, buchhaltung@acme.example, silver, DE, 2020-05-05, 1
c006, Sven Berg, sven@example.se, bronze, SE, 2024-02-29, 0
"""

ORDERS_TEXT = """
# order; customer; items; coupon; country; date
O-1001; c001; P-100:12,P-105:1; WELCOME10; DE; 2024-03-04
O-1002; c002; P-102:2,P-103:3; ; FR; 05.03.2024
O-1003; c003; P-109:1; SAVE5; US; 2024-03-06
O-1004; c004; P-107:4,P-108:2; ; CZ; 07.03.2024
O-1005; c005; P-110:3,P-106:2; BULK20; DE; 2024-03-08
O-1006; c006; P-101:20,P-111:1; ; SE; 2024-03-11
O-1007; c001; P-104:1; ; DE; 12.03.2024
O-1008; c003; P-100:2,P-103:1; ; US; 2024-03-15
"""

STOCK = {
    "P-100": 40,
    "P-101": 100,
    "P-102": 8,
    "P-103": 60,
    "P-104": 3,
    "P-105": 6,
    "P-106": 12,
    "P-107": 25,
    "P-108": 4,
    "P-109": 2,
    "P-110": 7,
    "P-111": 999,
}


def load_demo():
    customers = load_customers(CUSTOMERS_CSV)
    orders = parse_orders(ORDERS_TEXT, customers)
    return customers, orders, Inventory(STOCK)
