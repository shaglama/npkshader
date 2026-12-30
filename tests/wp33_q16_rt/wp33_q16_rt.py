#!/usr/bin/env python3
"""WP-SHD-33 (PORT-SHD-14, AT-SHD-25 & AT-SHD-24 q16_rt): Verifies src/rt/q16_rt.npk:
  - Compiles tests/test_q16_rt.npk under --extra-picky=no-wildx at -O0 and -O2;
  - Runs all 65,792 golden vectors, 1,000,000 PRNG lane-equality checks per function,
    and 2^20 full-int32 trap-freedom sweeps at both -O0 and -O2 (exit 0);
  - Verifies zero floats in all Q16.16 runtime IR functions (only q16_from_f32_* host
    entry converters may use float ops), zero indirect calls, zero recursion;
  - Scans q16_rt.npk source for trapping +, -, * operators outside wrapping ops (AT-SHD-24);
  - Runs scalarizer + SROA + ikos-pp + ikos-analyzer (NIKOS SAFE) on q16_rt.npk."""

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
PROG = ROOT / "tests/test_q16_rt.npk"
RT_SRC = ROOT / "src/rt/q16_rt.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')

ALLOWED_FLOAT_FUNCS = {
    "npk.q16_rt.q16_from_f32_clamped",
    "npk.q16_rt.q16_from_f32_range",
    "npk.q16_rt.q16_from_f32_clamped_x4",
}

# Trapping arithmetic operators (+, -, *) not followed by % and not part of ->, <=, >=, !=, ==
TRAPPING_ADD_RE = re.compile(r"(?<![+%\-])\+(?![+=%])")
TRAPPING_MUL_RE = re.compile(r"(?<![*])\*(?![*=%/])")
TRAPPING_SUB_RE = re.compile(r"(?<![\-%])-(?![\-=%>0-9])")


BITCAST_4XI1_RE = re.compile(
    r"^\s*(%[\w.]+)\s*=\s*insertelement <4 x i1> poison,\s*i1\s+([^\s,]+),\s*i64 0\n"
    r"\s*(%[\w.]+)\s*=\s*insertelement <4 x i1> \1,\s*i1\s+([^\s,]+),\s*i64 1\n"
    r"\s*(%[\w.]+)\s*=\s*insertelement <4 x i1> \3,\s*i1\s+([^\s,]+),\s*i64 2\n"
    r"\s*(%[\w.]+)\s*=\s*insertelement <4 x i1> \5,\s*i1\s+([^\s,]+),\s*i64 3\n"
    r"\s*(%[\w.]+)\s*=\s*bitcast <4 x i1> \7 to i4$",
    re.M,
)


def lower_bitcast_4xi1(ir_text: str) -> str:
    """Semantically exact lowering of scalarized `<4 x i1> -> i4` bitcasts (emitted by npkc's
    any-lane shift guard) so IKOS's AR type builder can analyze SIMD code without losing checks."""
    def repl(m: re.Match[str]) -> str:
        a0, a1, a2, a3, dst = m.group(2), m.group(4), m.group(6), m.group(8), m.group(9)
        p = f"{dst}.bc"
        return (
            f"  {p}0 = zext i1 {a0} to i4\n"
            f"  {p}1 = zext i1 {a1} to i4\n"
            f"  {p}1s = shl i4 {p}1, 1\n"
            f"  {p}2 = zext i1 {a2} to i4\n"
            f"  {p}2s = shl i4 {p}2, 2\n"
            f"  {p}3 = zext i1 {a3} to i4\n"
            f"  {p}3s = shl i4 {p}3, 3\n"
            f"  {p}01 = or i4 {p}0, {p}1s\n"
            f"  {p}23 = or i4 {p}2s, {p}3s\n"
            f"  {dst} = or i4 {p}01, {p}23"
        )
    return BITCAST_4XI1_RE.sub(repl, ir_text)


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


def check_no_trapping_ops_in_source(path: Path) -> None:
    """AT-SHD-24 static scan: fail on trapping +, -, * in integer/SIMD functions of q16_rt.npk."""
    in_float_fn = False
    violations: list[str] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        code = raw_line.split("//", 1)[0]
        if "func:q16_from_f32_clamped" in code or "func:q16_from_f32_range" in code:
            in_float_fn = True
        if in_float_fn:
            if code.strip() == "};":
                in_float_fn = False
            continue
        if TRAPPING_ADD_RE.search(code) or TRAPPING_MUL_RE.search(code) or TRAPPING_SUB_RE.search(code):
            violations.append(f"line {lineno}: {code.strip()}")
    assert not violations, "trapping +, -, * found in q16_rt.npk:\n  " + "\n  ".join(violations[:10])


def check_q16_ir(ll_path: Path) -> int:
    text = ll_path.read_text(encoding="utf-8")
    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    rt_fns = {k: v for k, v in all_fns.items() if k.startswith("npk.q16_rt.") and ".vt." not in k}
    assert len(rt_fns) >= 60, f"expected >=60 functions in q16_rt IR, found {len(rt_fns)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in rt_fns.items()
        if nm not in ALLOWED_FLOAT_FUNCS
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in Q16.16 integer runtime IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in rt_fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in q16_rt IR:\n  " + "\n  ".join(indirect[:10])

    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & rt_fns.keys()
        for nm, body in rt_fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"recursion in q16_rt IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(rt_fns)


def main() -> None:
    check_no_trapping_ops_in_source(RT_SRC)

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

    with tempfile.TemporaryDirectory(prefix="npkshader-wp33-") as tmp:
        out = Path(tmp) / "test_q16_rt"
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

        n_funcs = check_q16_ir(ll)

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
                sys.exit("WP-SHD-33 FAIL: ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners)")
        else:
            # Inline SIMD helpers into nikos_proof_harness and scalarize <4 x i32>/<4 x i64>
            # vector ops so IKOS can type-check & formally prove every LUT access & division
            # over arbitrary unknown int32 inputs (no constant-folding cheat!).
            opt_ll = out.with_suffix(".opt.ll")
            fixed_ll = out.with_suffix(".fixed.ll")
            sroa_bc = out.with_suffix(".sroa.bc")
            pp_bc = out.with_suffix(".pp.bc")
            db_path = out.with_suffix(".db")
            domain = manifest["verify"]["nikos"]["domain"]
            passes = "internalize,globaldce,cgscc(inline),scalarizer,sroa,instcombine,early-cse,globaldce"
            subprocess.run(
                [
                    str(opt), "-S",
                    f"-passes={passes}",
                    "-inline-threshold=100000",
                    "-internalize-public-api-list=npk.test_q16_rt.nikos_proof_harness",
                    str(ll),
                    "-o",
                    str(opt_ll),
                ],
                check=True,
            )
            fixed_ll.write_text(lower_bitcast_4xi1(opt_ll.read_text(encoding="utf-8")), encoding="utf-8")
            subprocess.run([str(opt), "-passes=verify", str(fixed_ll), "-o", str(sroa_bc)], check=True)
            subprocess.run([ikos_pp, "-opt=basic", str(sroa_bc), "-o", str(pp_bc)], check=True)
            subprocess.run(
                [
                    ikos_an, f"-d={domain}", "-a=boa", "-a=dbz", "-a=nullity", "-a=prover",
                    "--entry-points=npk.test_q16_rt.nikos_proof_harness",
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
            assert bad == 0 and ok > 0, f"NIKOS failed on test_q16_rt: {bad} warnings/errors, {ok} ok"
            nikos_note = f"NIKOS SAFE ({ok + unr} checks: {ok} ok, {unr} unreachable, 0 warnings, 0 errors)"

    print(
        f"WP-SHD-33 PASS (PORT-SHD-14, AT-SHD-25): Q16.16 scalar+x4 runtime verified "
        f"(65,792 golden vectors, 1M PRNG lane-equality/fn, 2^20 full-i32 trap sweep/fn, "
        f"{n_funcs} IR funcs, 0 trapping ops, 0 indirect/recursion, -O0/-O2 exit 0, {nikos_note})"
    )


if __name__ == "__main__":
    main()
