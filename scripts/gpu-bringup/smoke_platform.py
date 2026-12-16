#!/usr/bin/env python3
"""Which smokes cannot exist on this platform, and why.

A test is absent from the binary when a `cfg` on the way to it is false: on the test itself, `#![cfg]` at the top of
its file, or on the `mod` declaration of every chain that compiles the file. The evaluation is three-valued: only the
platform predicates (windows, unix, target_os/family/arch/pointer_width, test) have a value here; features and
everything else are unknown. A test is reported absent only when a predicate is definitely false, and the runner
confirms it by seeing cargo run nothing, so a wrong answer here ends as a failure and never as a hidden test.
"""
from __future__ import annotations

import platform
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HOSTS = ("linux", "windows")
_MACHINES = {"amd64": "x86_64", "arm64": "aarch64"}
_SKIPPED_OR_KEPT = re.compile(r"""('(?:\\.|[^'\\\n])'|"(?:\\.|[^"\\])*")|(//[^\n]*|/\*.*?\*/)""", re.S)
_TOKEN = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|"(?:\\.|[^"\\])*"|[(),=]')
_MOD = re.compile(r"\bmod\s+([A-Za-z0-9_]+)\s*;")
_PATH_ATTR = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')
_CFG_ATTR = re.compile(r"#(!?)\[\s*cfg\s*\(")


def host_atoms(name: Optional[str] = None) -> Dict[str, object]:
    name = name or ("windows" if sys.platform.startswith(("win", "cygwin", "msys")) else "linux")
    machine = platform.machine().lower()
    windows = name == "windows"
    return {"test": True, "windows": windows, "unix": not windows, "target_os": name,
            "target_family": "windows" if windows else "unix",
            "target_arch": _MACHINES.get(machine, machine), "target_pointer_width": "64"}


def strip_comments(text: str) -> str:
    """Comments blanked (same length, so offsets keep their meaning); string and char literals are kept."""
    return _SKIPPED_OR_KEPT.sub(lambda m: m.group(1) or re.sub(r"[^\n]", " ", m.group(2)), text)


def _parse(tokens: List[str], i: int) -> Tuple[tuple, int]:
    word = tokens[i]
    if i + 1 < len(tokens) and tokens[i + 1] == "(":
        args, i = [], i + 2
        while tokens[i] != ")":
            node, i = _parse(tokens, i)
            args.append(node)
            i += tokens[i] == ","
        return (word, args), i + 1
    if i + 1 < len(tokens) and tokens[i + 1] == "=":
        return ("=", word, tokens[i + 2].strip('"')), i + 3
    return ("flag", word), i + 1


def _combine(values: List[Optional[bool]], decisive: bool) -> Optional[bool]:
    if decisive in values:
        return decisive
    return None if None in values else not decisive


def _value(node: tuple, atoms: Dict[str, object]) -> Optional[bool]:
    head = node[0]
    if head == "flag":
        found = atoms.get(node[1])
        return found if isinstance(found, bool) else None
    if head == "=":
        found = atoms.get(node[1])
        return found == node[2] if isinstance(found, str) else None
    values = [_value(a, atoms) for a in node[1]]
    if head == "not":
        return None if values[0] is None else not values[0]
    return _combine(values, head == "any") if head in ("all", "any") else None


def evaluate(predicate: str, atoms: Dict[str, object]) -> Optional[bool]:
    try:
        return _value(_parse(_TOKEN.findall(predicate), 0)[0], atoms)
    except IndexError:
        return None


def _predicate_at(text: str, start: int) -> str:
    """The text inside the parentheses that open just before `start`."""
    depth = 1
    for m in re.finditer(r'"(?:\\.|[^"\\])*"|[()]', text[start:]):
        depth += {"(": 1, ")": -1}.get(m.group(0), 0)
        if depth == 0:
            return text[start : start + m.start()]
    return ""


def cfgs(text: str, inner: bool = False) -> List[str]:
    return [_predicate_at(text, m.end()) for m in _CFG_ATTR.finditer(text) if bool(m.group(1)) == inner]


def attribute_start(text: str, position: int) -> int:
    """Where the attributes of the item at `position` can begin: after the previous statement or block."""
    return max(text.rfind(c, 0, position) for c in ";{}") + 1


class ModuleTree:
    """The `mod` declarations of one crate: which file compiles which, under which cfg."""

    def __init__(self, crate_dir: Path, root: Path, host: Optional[str] = None):
        self.root, self.atoms = root, host_atoms(host)
        self.texts = {p.resolve(): strip_comments(p.read_text(encoding="utf-8", errors="replace"))
                      for p in crate_dir.rglob("*.rs") if "target" not in p.relative_to(crate_dir).parts}
        self.parents: Dict[Path, List[Tuple[Path, List[str]]]] = {}
        declarations = [(p, m.group(1), text[attribute_start(text, m.start()) : m.start()])
                        for p, text in self.texts.items() for m in _MOD.finditer(text)]
        self.by_path = {(p.parent / a.group(1)).resolve() for p, _, attrs in declarations
                        for a in _PATH_ATTR.finditer(attrs)}
        for declaring, name, attrs in declarations:
            self.parents.setdefault(self._target(declaring, name, attrs), []).append((declaring, cfgs(attrs)))

    def _target(self, declaring: Path, name: str, attrs: str) -> Path:
        path = _PATH_ATTR.search(attrs)
        if path:
            return (declaring.parent / path.group(1)).resolve()
        own_dir = (declaring.name in ("lib.rs", "main.rs", "mod.rs") or declaring in self.by_path
                   or declaring.parent.name in ("tests", "examples", "benches", "bin"))
        base = declaring.parent if own_dir else declaring.parent / declaring.stem
        flat = base / f"{name}.rs"
        return flat if flat in self.texts else base / name / "mod.rs"

    def _false_cfg(self, predicates: List[str], where: Path) -> str:
        for predicate in predicates:
            if evaluate(predicate, self.atoms) is False:
                spelled = " ".join(predicate.split())
                return (f"cfg({spelled}) in {where.relative_to(self.root.resolve()).as_posix()} is false on "
                        f"{self.atoms['target_os']}/{self.atoms['target_arch']}")
        return ""

    def _file_absent(self, path: Path, seen: frozenset) -> str:
        text = self.texts.get(path, "")
        inner = self._false_cfg(cfgs(text.split("{", 1)[0], inner=True), path)
        if inner or path in seen:
            return inner
        reasons = [self._false_cfg(predicates, parent) or self._file_absent(parent, seen | {path})
                   for parent, predicates in self.parents.get(path, [])]
        return reasons[0] if reasons and all(reasons) else ""

    def why_absent(self, path: Path, ignore_at: int, fn_at: int) -> str:
        """Empty when the test can exist here; otherwise the cfg that removes it."""
        path = path.resolve()
        text = self.texts.get(path, "")
        own = cfgs(text[attribute_start(text, ignore_at) : fn_at])
        return self._false_cfg(own, path) or self._file_absent(path, frozenset())
