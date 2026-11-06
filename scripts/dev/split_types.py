#!/usr/bin/env python3
"""Move the types, consts and statics of an oversized Rust module file into child modules (STRA-338).

The companion of split_module.py (which moves fns and impls): `foo.rs` keeps its `use` lines, fns, impls and nested
modules; every top-level struct, enum, union, trait, type alias, const and static moves into `foo/<name>_types.rs` groups of
about --target lines, each starting with `use super::*;`. A private item becomes `pub(super)` (so its siblings and the
parent still see it), the private fields of a moved struct become `pub(super)`, `super::` paths shift one level, and the
parent re-exports every moved name with its old visibility. The compiler judges the result.

Usage: scripts/dev/split_types.py [--dry-run] [--target 250] FILE.rs...
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from rustsplit.typesplit import plan_type_split  # noqa: E402
from split_module import child_dir, path_targets, read, write  # noqa: E402


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--target", type=int, default=250)
    args = parser.parse_args(argv)
    loaded = path_targets()
    for path in args.files:
        directory = child_dir(path)
        integration_root = path.parent.name == "tests" and path.parent.parent.joinpath("Cargo.toml").exists()
        plain = path.name not in ("mod.rs", "lib.rs", "main.rs")
        explicit = directory.name if plain and (path.name in loaded or integration_root) else None
        existing = {p.stem for p in directory.glob("*.rs")} if directory.is_dir() else set()
        plan = plan_type_split(read(path), args.target, explicit, existing | {path.stem, "tests"})
        if plan is None:
            print(f"skipped {path} no type, const or static to move")
            continue
        parent, children = plan
        print(f"split {path} -> {len(children)} modules, parent {parent.count(chr(10))} lines")
        if args.dry_run:
            continue
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in children.items():
            write(directory / f"{name}.rs", text)
        write(path, parent)


if __name__ == "__main__":
    main(sys.argv[1:])
