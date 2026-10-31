def truncate(text, width):
    if len(text) <= width:
        return text
    return text[: width - 1] + "~"


def join_nonempty(parts, sep=", "):
    return sep.join(p for p in parts if p)
