import re


def truncate(text, width):
    if len(text) <= width:
        return text
    return text[: width - 1] + "~"


def slugify(text):
    """Make a url friendly name (used by the old web shop export)."""
    text = re.sub(r"[^a-z0-9]+", "-", text.lower())
    return text.strip("-")


def join_nonempty(parts, sep=", "):
    return sep.join(p for p in parts if p)
