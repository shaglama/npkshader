#!/usr/bin/env python3
"""WP-SHD-04 (PORT-SHD-03, AT-SHD-04): Verifies preprocessor-free UTF-8 NpkSL/WGSL
tokenizer, exact integer decimal-to-IEEE-754 f32 conversion (85 reference bit patterns),
WGSL keyword/reserved-word rejection, zero floats/indirect/recursion in lexer_wgsl IR,
-O0/-O2 parity, and NIKOS soundness."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
PROG = ROOT / "tests/wp04_lexer_wgsl/wp04_lexer_wgsl.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')


def find_tool(env_key: str, name: str, *fallbacks: Path) -> Path:
    val = os.environ.get(env_key)
    if val:
        p = Path(val)
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise RuntimeError(f"{env_key}={val} is not executable")
    found = shutil.which(name)
    if found:
        return Path(found)
    for fb in fallbacks:
        if fb.is_file() and os.access(fb, os.X_OK):
            return fb
    raise RuntimeError(f"{name} not found (set {env_key})")


def check_lexer_ir(ll_path: Path) -> int:
    text = ll_path.read_text(encoding="utf-8")
    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    lex_fns = {k: v for k, v in all_fns.items() if k.startswith("npk.lexer_wgsl.") and ".vt." not in k}
    assert len(lex_fns) >= 18, f"expected >=18 functions in lexer_wgsl IR, found {len(lex_fns)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in lex_fns.items()
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in lexer_wgsl IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in lex_fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in lexer_wgsl IR:\n  " + "\n  ".join(indirect[:10])

    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & lex_fns.keys()
        for nm, body in lex_fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"recursion in lexer_wgsl IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(lex_fns)


def main() -> None:
    manifest = tomllib.loads((ROOT / "nitpick.toml").read_text(encoding="utf-8"))
    tc = manifest["toolchain"]
    llvm_bin = Path(os.environ.get("LLVM_BIN", "/usr/lib/llvm-20/bin"))

    npkc = find_tool("NPKC", "npkc", Path.home() / ".local/bin/npkc")
    npkrt_env = os.environ.get("NPKRT")
    if npkrt_env:
        npkrt = Path(npkrt_env)
    else:
        npkrt = Path.home() / ".local/lib/nitpick/npkrt.o"
        if not npkrt.is_file():
            npkrt = npkc.with_name("npkrt.o")
    assert npkrt.is_file(), f"npkrt.o not found: {npkrt}"

    opt = llvm_bin / "opt" if (llvm_bin / "opt").is_file() else find_tool("OPT", "opt")
    llc = llvm_bin / "llc" if (llvm_bin / "llc").is_file() else find_tool("LLC", "llc")
    lld = llvm_bin / "ld.lld" if (llvm_bin / "ld.lld").is_file() else find_tool("LLD", "ld.lld")

    with tempfile.TemporaryDirectory(prefix="npkshader-wp04-") as tmp:
        out = Path(tmp) / "wp04_lexer_wgsl"
        ll = out.with_suffix(".ll")
        subprocess.run([str(npkc), "--extra-picky=no-wildx", str(PROG), "-o", str(ll)], check=True)
        o2_ll = out.with_suffix(".O2.ll")
        subprocess.run([str(opt), *tc["opt-flags"], str(ll), "-o", str(o2_ll)], check=True)
        for suffix, flags, ir_in in (
            (".O0", tc["llc-flags"], ll),
            (".O2", tc["llc-opt-flags"], o2_ll),
        ):
            obj = out.with_suffix(suffix + ".o")
            exe = out.with_suffix(suffix)
            subprocess.run([str(llc), *flags, str(ir_in), "-o", str(obj)], check=True)
            subprocess.run([str(lld), *tc["lld-flags"], "-o", str(exe), str(obj), str(npkrt)], check=True)
            res = subprocess.run([str(exe)], check=False)
            assert res.returncode == 0, f"{exe.name} exited {res.returncode}"

        n_funcs = check_lexer_ir(ll)

        def resolve_nikos(env_key: str, default_name: str) -> str:
            if env_key in os.environ:
                return shutil.which(os.environ[env_key]) or ""
            return shutil.which(default_name) or str(Path.home() / ".local/bin" / default_name)

        ikos_pp = resolve_nikos("IKOS_PP", "ikos-pp")
        ikos_an = resolve_nikos("IKOS_ANALYZER", "ikos-analyzer")
        has_nikos = bool(ikos_pp and ikos_an and os.access(ikos_pp, os.X_OK) and os.access(ikos_an, os.X_OK))
        if not has_nikos:
            if os.environ.get("NPKSHADER_ALLOW_NO_NIKOS") == "1":
                nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
            else:
                sys.exit("WP-SHD-04 FAIL: ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners)")
        else:
            sroa_bc = out.with_suffix(".sroa.bc")
            pp_bc = out.with_suffix(".pp.bc")
            db_path = out.with_suffix(".db")
            domain = manifest["verify"]["nikos"]["domain"]
            subprocess.run([str(opt), "-passes=sroa,early-cse,correlated-propagation", str(ll), "-o", str(sroa_bc)], check=True)
            subprocess.run([ikos_pp, "-opt=basic", str(sroa_bc), "-o", str(pp_bc)], check=True)
            subprocess.run(
                [
                    ikos_an, f"-d={domain}", "-a=boa", "-a=dbz", "-a=nullity", "-a=prover",
                    "--entry-points=npk.wp04_lexer_wgsl.nikos_proof_harness",
                    str(pp_bc), "-o", str(db_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            counts = dict(sqlite3.connect(db_path).execute("SELECT status, COUNT(*) FROM checks GROUP BY status").fetchall())
            ok = counts.get(0, 0)
            unr = counts.get(3, 0)
            bad = sum(v for k, v in counts.items() if k not in (0, 3))
            assert bad == 0 and ok > 0, f"NIKOS failed on wp04_lexer_wgsl: {bad} warnings/errors, {ok} ok"
            nikos_note = f"NIKOS SAFE ({ok + unr} checks: {ok} ok, {unr} unreachable, 0 warnings, 0 errors)"

    print(
        f"WP-SHD-04 PASS (PORT-SHD-03, AT-SHD-04): NpkSL/WGSL lexer verified "
        f"(85 exact IEEE-754 f32 patterns, UTF-8/NUL/1MiB/preprocessor/WGSL reserved words, "
        f"{n_funcs} IR funcs with 0 floats/indirect/recursion, -O0/-O2 exit 0, {nikos_note})"
    )


if __name__ == "__main__":
    main()
