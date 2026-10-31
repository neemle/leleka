"""The single date parser for every text format the shop reads."""

import re
from datetime import date

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_YEAR_FIRST = re.compile(r"^(\d{4})([-/])(\d{1,2})\2(\d{1,2})$")
_DAY_FIRST = re.compile(r"^(\d{1,2})([./])(\d{1,2})\2(\d{4})$")
_NAMED = re.compile(r"^([A-Za-z]{3,9}) (\d{1,2}), (\d{4})$")


def parse_date(text: str) -> date:
    """Parse YYYY-MM-DD, YYYY/MM/DD, D.M.YYYY, D/M/YYYY or 'Mon D, YYYY'; raise ValueError otherwise."""
    value = text.strip()
    m = _YEAR_FIRST.match(value)
    if m:
        return date(int(m.group(1)), int(m.group(3)), int(m.group(4)))
    m = _DAY_FIRST.match(value)
    if m:
        return date(int(m.group(4)), int(m.group(3)), int(m.group(1)))
    m = _NAMED.match(value)
    if m and m.group(1)[:3].lower() in _MONTHS:
        month = _MONTHS.index(m.group(1)[:3].lower()) + 1
        return date(int(m.group(3)), month, int(m.group(2)))
    raise ValueError("unrecognised date: %r" % text)
