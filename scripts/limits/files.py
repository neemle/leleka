"""Reading and scanning one source file."""
import dataclasses

from . import model, policy, pyscan, rscan


def read(root, rel):
    return (root / rel).read_text(encoding="utf-8", errors="replace")


def scan_text(pol, rel, text):
    """([Fn], {wide line numbers}) of a source text; a function in a test file is a test function."""
    wide = model.wide_lines(text, pol.limits["width"], pol.tab_width)
    in_test_file = policy.is_test_path(rel)
    if policy.language(pol, rel) == "python":
        try:
            fns = pyscan.scan(text, wide)
        except SyntaxError:
            fns = []
    else:
        fns = rscan.scan(text, wide)
    return [dataclasses.replace(fn, test=fn.test or in_test_file) for fn in fns], wide


def scan_file(root, pol, rel):
    return scan_text(pol, rel, read(root, rel))