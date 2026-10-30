from decimal import ROUND_HALF_UP, Decimal


def money(value):
    return Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def fmt_money(value):
    return "{:,.2f}".format(money(value))


def fmt_pct(rate):
    return "{:.1f}%".format(Decimal(rate) * 100)
