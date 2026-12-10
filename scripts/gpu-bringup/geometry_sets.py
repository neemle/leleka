#!/usr/bin/env python3
"""Build a named per-shape kernel set (leleka_geometry.cuh) beside the sealed Flash-Next assets.

    geometry_sets.py --set q4_lite --toolkit DIR --headers 41cf05a0=DIR --headers 2b726ba68=DIR --headers 5b734e42=DIR
                     --work FRESH_DIR [--out crates/cuda-driver]

Reads geometry-sets.json.  Writes only OUT/ptx-<suffix>/, OUT/ptx-<suffix>-sm86/ and the work directory; a sealed
Flash-Next file is read and never written.  Each --headers DIR is a Strata checkout of that commit (it holds include/,
src/, third_party/ggml/).  No GPU is used.

Contract of a set, so the loader can swap module bytes by model profile and nothing else:
  * file name <stem>_<suffix>.ptx, stored with the same trailing NUL as its Flash-Next counterpart;
  * the same entry names (the path-hashed C++ names are rewritten to the Flash-Next ones; a template argument that
    follows the shape keeps the Flash-Next name of the same role) and the same parameter lists - checked here;
  * an asset may add entries Flash-Next does not have ("added_entries": new name -> the Flash-Next entry whose
    parameter list it must have), or be a module of its own ("name", "like": the Flash-Next module whose signatures it
    follows, "like_names": [new, old] text pairs mapping every entry to its counterpart there, "entry_count"), or a
    module with no counterpart at all ("name", "own": true, no "like", no "headers"): nothing is compared;
  * the sm_86 companion is sm86_assets.retarget() of the sm_120 text (stored without a NUL), assembled with ptxas.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from sm86_assets import retarget  # noqa: E402

# a length-prefixed anonymous-namespace identifier inside a mangled name
_NS = re.compile(r"(\d+)(?=_(?:INTERNAL|GLOBAL__N_)_[0-9a-f]{8}_)")
_ENTRY = re.compile(r"(?m)^(?:\.visible\s+)?\.entry\s+([\w$]+)\s*\(([^)]*)\)")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def body(b: bytes) -> bytes:
    return b[:-1] if b.endswith(b"\0") else b


def each_namespace(text: str, repl) -> str:
    """Replace every anonymous-namespace component (its length prefix included) with repl(identifier)."""
    out, at = [], 0
    for m in _NS.finditer(text):
        if m.start() < at:
            continue
        end = m.end() + int(m.group(1))
        out += [text[at:m.start()], repl(text[m.end():end])]
        at = end
    return "".join(out) + text[at:]


def without_process_number(ident: str) -> str:
    """nvcc ends some identifiers with its process number; drop it so that two builds give the same bytes."""
    ident = re.sub(r"(_cu_[0-9a-f]{8})_\d+$", r"\1", ident)
    return f"{len(ident)}{ident}"


def entries(text: str) -> dict:
    """entry name -> parameter types, e.g. ['.param .u64', '.param .align 8 .b8[112]']."""
    out = {}
    for name, params in _ENTRY.findall(text):
        types = []
        for p in params.split(","):
            # ".ptr .align N" is a compiler hint about the pointee, not part of the kernel's ABI
            p = re.sub(r" \.ptr(?: \.(?:global|local|shared|const))?(?: \.align \d+)?", "", " ".join(p.split()))
            if p:
                types.append(re.sub(r"[\w$]+(\[\d+\])?$", lambda m: m.group(1) or "", p).strip())
        out[name] = types
    return out


def rename_to_sealed(text: str, sealed: dict, new_entries=()) -> tuple:
    """Give every entry of `text` the name its counterpart has in the sealed module; `new_entries` have none."""
    mine = {n: p for n, p in entries(text).items() if n not in new_entries}
    plain = lambda n: each_namespace(n, lambda _: "NS")
    loose = lambda n: re.sub(r"Li\d+E", "LiNE", plain(n))
    mapping, free = {}, dict(sealed)
    for key in (plain, loose):
        left = [n for n in mine if n not in mapping]
        for group in sorted({key(n) for n in left}):
            a = [n for n in left if key(n) == group]
            b = [n for n in free if key(n) == group]
            if len(a) != len(b):
                continue
            order = lambda n: [int(v) for v in re.findall(r"Li(\d+)E", n)]
            for x, y in zip(sorted(a, key=order), sorted(b, key=order)):
                mapping[x] = y
                del free[y]
    unmatched = sorted(set(mine) - set(mapping))
    if unmatched or free:
        raise SystemExit(f"entry names do not pair up: new {unmatched} sealed {sorted(free)}")
    changed = [(a, b) for a, b in mapping.items() if a != b]
    if changed:
        table = dict(changed)
        pattern = re.compile("|".join(re.escape(a) for a in sorted(table, key=len, reverse=True)))
        text = pattern.sub(lambda m: table[m.group(0)], text)
    return text, len(changed)


def counterparts(got: dict, asset: dict) -> dict:
    """new entry name -> the sealed entry whose parameter list it must have."""
    if "like" not in asset:
        extra = asset.get("added_entries", {})
        absent = sorted(set(extra) - set(got))
        if absent:
            raise SystemExit(f"added entries are not in the module: {absent}")
        return {n: extra.get(n, n) for n in got}
    if len(got) != asset["entry_count"]:
        raise SystemExit(f"{asset['name']}: {len(got)} entries, not {asset['entry_count']}")
    out = {}
    for name in got:
        old_name = name
        for new, old in asset["like_names"]:
            old_name = old_name.replace(new, old)
        out[name] = old_name
    return out


def check_parameters(stem: str, got: dict, sealed: dict, pairs: dict):
    differing = sorted(n for n in got if got[n] != sealed.get(pairs[n]))
    if differing:
        raise SystemExit(f"{stem}: parameter lists differ from the sealed module: "
                         + "; ".join(f"{n}: {sealed.get(pairs[n])} -> {got[n]}" for n in differing))


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=3600)
    if p.returncode:
        raise SystemExit(" ".join(map(str, cmd)) + "\n" + (p.stderr or p.stdout)[-4000:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--toolkit", required=True)
    ap.add_argument("--headers", action="append", default=[], metavar="COMMIT=DIR")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=str(ROOT / "crates/cuda-driver"))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    spec = json.loads((HERE / "geometry-sets.json").read_text())
    shape = spec["sets"][args.set]
    headers = {k: Path(v).resolve() for k, v in (h.split("=", 1) for h in args.headers)}
    work = Path(args.work).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"--work must be empty: {work}")
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out).resolve()
    suffix = shape["suffix"]
    d120, d86 = out / f"ptx-{suffix}", out / f"ptx-{suffix}-sm86"
    d120.mkdir(parents=True, exist_ok=True)
    d86.mkdir(parents=True, exist_ok=True)
    nvcc, ptxas = Path(args.toolkit) / "bin/nvcc", Path(args.toolkit) / "bin/ptxas"

    def one(asset):
        own = asset.get("own", False)  # a module with no Flash-Next counterpart: nothing to compare with
        flash_next = asset.get("like", asset.get("ptx"))
        stem = asset.get("name") or Path(flash_next).stem
        commit = asset.get("headers")
        if commit and commit not in headers:
            raise SystemExit(f"{stem}: needs --headers {commit}=DIR")
        cu = asset["cu"]
        extra = []
        if "derive" in asset:
            # a source whose bytes are pinned elsewhere: the shape edit is applied to a copy, counted
            text = (ROOT / cu).read_text()
            for old, new, count in asset["derive"]:
                if text.count(old) != count:
                    raise SystemExit(f"{stem}: derivation '{old}' matched {text.count(old)} times, not {count}")
                text = text.replace(old, new)
            copy = work / f"{Path(cu).stem}_{suffix}.cu"
            copy.write_text(text)
            extra = [f"-I{ROOT / Path(cu).parent}"]
            cu = str(copy)
        includes = []
        for inc in asset["includes"]:
            if commit and inc.startswith("strata-41cf05a0/"):
                includes.append(f"-I{headers[commit] / inc.split('/', 1)[1]}")
            else:
                includes.append(f"-I{inc}")
        raw = work / f"{stem}_{suffix}.raw.ptx"
        run([str(nvcc), *asset["flags"], *includes, *extra, f"-D{shape['define']}", cu, "-o", str(raw)], ROOT)

        built = each_namespace(raw.read_bytes().decode("latin-1"), without_process_number)
        if own:
            text, renamed, nul = built, 0, b"\0"
            got = entries(text)
        else:
            sealed = (ROOT / flash_next).read_bytes()
            sealed_entries = entries(body(sealed).decode("latin-1"))
            if "like" in asset:
                text, renamed = built, 0
            else:
                text, renamed = rename_to_sealed(built, sealed_entries, asset.get("added_entries", {}))
            got = entries(text)
            check_parameters(stem, got, sealed_entries, counterparts(got, asset))
            nul = b"\0" if sealed.endswith(b"\0") else b""
        data = text.encode("latin-1") + nul
        # companions are stored without a NUL, as in ptx-sm86/ (the loader appends it)
        data86, rules = retarget(text.encode("latin-1"))
        name = f"{stem}_{suffix}.ptx"
        (d120 / name).write_bytes(data)
        (d86 / name).write_bytes(data86)
        check = work / f"{stem}_{suffix}.sm86.ptx"
        check.write_bytes(data86)
        run([str(ptxas), "-arch=sm_86", str(check), "-o", str(work / f"{stem}.sm86.o")], ROOT)
        run([str(ptxas), "-arch=sm_120", str(raw), "-o", str(work / f"{stem}.sm120.o")], ROOT)
        return {
            "set": args.set, "kernel": stem, "file": f"ptx-{suffix}/{name}", "bytes": len(data), "sha256": sha(data),
            "sm86_file": f"ptx-{suffix}-sm86/{name}", "sm86_bytes": len(data86), "sm86_sha256": sha(data86),
            "sm86_key": sha(body(data)), "sm86_rules": rules, "trailing_nul": bool(nul), "entries": len(got),
            "entries_renamed_to_sealed": renamed, "flash_next_file": asset.get("ptx"), "source": asset["cu"],
            "source_derived": "derive" in asset, "flags": asset["flags"], "strata_headers": commit,
            **({"entries_added": sorted(asset["added_entries"])} if "added_entries" in asset else {}),
            **({"signatures_of": asset["like"]} if "like" in asset else {}),
        }

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, spec["assets"]))
    manifest = {"set": args.set, "define": shape["define"], "shape": shape["shape"],
                "nvcc": subprocess.run([str(nvcc), "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1],
                "not_in_set": shape["not_in_set"], "assets": rows}
    (d120 / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")
    print(f"{args.set}: {len(rows)} kernels, sm_120 and sm_86, ptxas clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
