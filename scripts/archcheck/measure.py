"""Measurements taken from the workspace: package graph, file sizes, source pattern counts."""
import json
import pathlib
import re
import subprocess

TEST_DIRS = ("tests",)


def load_metadata(root):
    """Workspace packages with their normal internal and external dependencies."""
    cmd = ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    meta = json.loads(subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout)
    internal = {p["name"] for p in meta["packages"]}
    return sorted((_package(p, internal) for p in meta["packages"]), key=lambda p: p["name"])


def _package(raw, internal):
    normal = [d["name"] for d in raw["dependencies"] if d["kind"] is None]
    return {
        "name": raw["name"],
        "dir": pathlib.Path(raw["manifest_path"]).parent,
        "normal": sorted({n for n in normal if n in internal}),
        "external": sorted({n for n in normal if n not in internal}),
    }


def rust_files(directory):
    """Every .rs file under a directory except build output."""
    for path in sorted(directory.rglob("*.rs")):
        if "target" not in path.relative_to(directory).parts:
            yield path


def _text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def file_lines(root, packages):
    """{relative posix path: line count} for every .rs file in a workspace package."""
    sizes = {}
    for pkg in packages:
        for path in rust_files(pkg["dir"]):
            sizes[path.relative_to(root).as_posix()] = len(_text(path).splitlines())
    return sizes


def mechanical_names(root, packages, config):
    """Sorted relative paths of the .rs files whose NAME is a leftover of a mechanical split (`impl_*.rs`,
    `*_fn.rs`, `*_<N>.rs`): a name must say what the module is and what it is for. `allow` lists legitimate stems."""
    bad = [re.compile(p) for p in config.get("patterns", [])]
    ok = [re.compile(p) for p in config.get("allow", [])]
    found = set()
    for pkg in packages:
        for path in rust_files(pkg["dir"]):
            if any(p.search(path.name) for p in bad) and not any(p.search(path.name) for p in ok):
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


def is_test_file(path, src):
    """A test module in its own file counts like the inline `#[cfg(test)]` module it replaces."""
    parts = path.relative_to(src).parts
    return path.name == "tests.rs" or path.name.endswith("_tests.rs") or any(d in parts[:-1] for d in TEST_DIRS)


def production_lines(text):
    """Lines before the first `#[cfg(test)]` module (column 0, followed by `mod`); comment lines are dropped.
    An inline module under another test cfg (`#[cfg(all(test, ...))]` then `mod x {`) is skipped up to its closing
    `}` at column 0; the code after it still counts."""
    lines = text.splitlines()
    kept = []
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if line.startswith("#[cfg(test)]") and following.startswith("mod "):
            break
        skipped_to = _test_module_declaration_end(lines, index)
        if skipped_to is None and _opens_test_block(line, following):
            skipped_to = _after_block(lines, index + 1)
        if skipped_to is not None:
            index = skipped_to
            continue
        if not line.lstrip().startswith("//"):
            kept.append(line)
        index += 1
    return kept


def _opens_test_block(line, following):
    """A test cfg line whose next line opens an inline `mod x {` block."""
    opens_block = following.startswith("mod ") and following.rstrip().endswith("{")
    return _is_test_cfg(line) and line.startswith("#[cfg(") and opens_block


def _test_module_declaration_end(lines, index):
    """Index after a `mod x;` declaration that a test cfg line starts and further attributes (`#[path = ...]`) follow;
    the declaration is test code, the production code after it still counts. None when `index` starts no such one."""
    following = lines[index + 1] if index + 1 < len(lines) else ""
    if not (_is_test_cfg(lines[index]) and lines[index].startswith("#[cfg(") and following.startswith("#[")):
        return None
    cursor = index + 1
    while cursor < len(lines) and lines[cursor].startswith("#["):
        cursor += 1
    declaration = lines[cursor] if cursor < len(lines) else ""
    names_a_module = declaration.startswith(("mod ", "pub mod ", "pub(crate) mod "))
    return cursor + 1 if names_a_module and declaration.rstrip().endswith(";") else None


def _after_block(lines, start):
    """Index of the line after the column-0 `}` that closes the block opened at `start`."""
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("}"):
            return index + 1
    return len(lines)


def count_patterns(packages, patterns, exceptions=(), excused=None):
    """{"<pattern id>:<crate>": n} for the non-zero counts, over production code in src/ only
    (test files and modules declared under a test cfg are skipped). A file named by an entry of `exceptions`
    ({"crate", "file", "ratchet", "reason"}; `file` is relative to the crate directory) is not counted for that
    ratchet; the hits it excused are added to `excused` ({(crate, file, ratchet): n}) when it is given."""
    compiled = [(p["id"], re.compile(p["regex"]), bool(p.get("ignore_imports"))) for p in patterns]
    counts = {}
    for pkg in packages:
        skip = {(e["file"], e["ratchet"]) for e in exceptions if e["crate"] == pkg["name"]}
        for pid, n in _package_counts(pkg["dir"] / "src", compiled, skip, pkg["name"], excused).items():
            counts[f"{pid}:{pkg['name']}"] = n
    return counts


_MOD_LINE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;")
_PATH_ATTR = re.compile(r'#\[path\s*=\s*"([^"]+)"\]')


def test_only_modules(src):
    """Files compiled only for tests: a `mod x;` declared under a `#[cfg(...test...)]` attribute (with or without a
    `#[path]`), and every module those files declare in turn. `_under_test_module` extends this to the files below
    such a module."""
    declared = {path.resolve(): _declarations(_text(path)) for path in rust_files(src)}
    queue = [
        target
        for path, decls in declared.items()
        for name, explicit, tested in decls
        if tested and (target := _module_file(path, name, explicit)) is not None
    ]
    found = set()
    while queue:
        owner = queue.pop()
        if owner not in found:
            found.add(owner)
            queue.extend(_declared_targets(owner, declared.get(owner, [])))
    return found


def _declared_targets(owner, decls):
    """The module files `owner` declares through `mod x;` lines."""
    targets = (_module_file(owner, name, explicit) for name, explicit, _ in decls)
    return [target for target in targets if target is not None]


def _declarations(text):
    """[(module name, #[path] value or None, declared under a test cfg)] of the `mod x;` lines of a file."""
    out = []
    attrs = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#[") or (attrs and _unbalanced(" ".join(attrs))):
            attrs.append(stripped)
            continue
        decl = _MOD_LINE.match(stripped)
        if decl:
            block = " ".join(attrs)
            explicit = _PATH_ATTR.search(block)
            out.append((decl.group(1), explicit.group(1) if explicit else None, _is_test_cfg(block)))
        attrs = []
    return out


def _unbalanced(text):
    return text.count("[") > text.count("]") or text.count("(") > text.count(")")


def _is_test_cfg(block):
    return "cfg(" in block and re.search(r"\btest\b", block) is not None and "not(test" not in block


def _module_file(declaring, name, explicit):
    here = declaring.parent
    if explicit:
        target = (here / explicit).resolve()
        return target if target.is_file() else None
    base = here if declaring.name in ("lib.rs", "main.rs", "mod.rs") else here / declaring.stem
    for candidate in (base / f"{name}.rs", base / name / "mod.rs"):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _under_test_module(path, test_files):
    """The file itself or a file in the directory a test-only module owns (`x.rs` owns `x/`, `mod.rs` its folder)."""
    resolved = path.resolve()
    for owner in test_files:
        folder = owner.parent if owner.name == "mod.rs" else owner.with_suffix("")
        if resolved == owner or resolved.is_relative_to(folder):
            return True
    return False


# a `use` statement of any length: a name in an import list is not a use of it (patterns with "ignore_imports")
_USE_STATEMENT = re.compile(r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?use\b[^;]*;[ \t]*\n?")


def _file_hits(path, compiled):
    """{pattern id: hits} of the production code of one file."""
    text = _text(path)
    rows = production_lines(text)
    rows_without_imports = production_lines(_USE_STATEMENT.sub("", text))
    hits = {pid: sum(len(rx.findall(row)) for row in (rows_without_imports if ignore_imports else rows))
            for pid, rx, ignore_imports in compiled}
    return {pid: n for pid, n in hits.items() if n}


def _package_counts(src, compiled, skip=frozenset(), crate="", excused=None):
    totals = {}
    if not src.is_dir():
        return totals
    test_files = test_only_modules(src)
    for path in rust_files(src):
        if is_test_file(path, src) or _under_test_module(path, test_files):
            continue
        relative = path.relative_to(src.parent).as_posix()
        for pid, n in _file_hits(path, compiled).items():
            if (relative, pid) in skip:
                if excused is not None:
                    excused[(crate, relative, pid)] = n
            else:
                totals[pid] = totals.get(pid, 0) + n
    return totals
