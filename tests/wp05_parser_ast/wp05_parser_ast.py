#!/usr/bin/env python3
"""WP-SHD-05 (PORT-SHD-03, AT-SHD-04 & AT-SHD-05): Verifies src/frontend/parser_ast.npk:
  - Compiles & runs tests/wp05_parser_ast/wp05_parser_ast.npk via scripts/build.sh at -O0 and -O2;
  - Verifies zero floats, zero indirect calls, and ZERO stack recursion (direct or mutual)
    across all npk.parser_ast.* functions in LLVM IR (AT-SHD-05);
  - Runs hardened scripts/verify_nikos.sh (SAFE, 0 errors, 0 unproven) locally
    (skipped out loud only when NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners);
  - Runs 5 planted-fault mutation controls against copies of parser_ast.npk."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/build.sh"
VERIFY_NIKOS_SH = ROOT / "scripts/verify_nikos.sh"
PROG = ROOT / "tests/wp05_parser_ast/wp05_parser_ast.npk"
PARSER_SRC = ROOT / "src/frontend/parser_ast.npk"
LEXER_SRC = ROOT / "src/frontend/lexer_wgsl.npk"
AST_TYPES_SRC = ROOT / "src/contracts/ast_types.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')


def check_parser_ir(ll_path: Path) -> int:
    text = ll_path.read_text(encoding="utf-8")
    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    parser_fns = {k: v for k, v in all_fns.items() if k.startswith("npk.parser_ast.") and ".vt." not in k}
    assert len(parser_fns) >= 25, f"expected >=25 functions in parser_ast IR, found {len(parser_fns)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in parser_fns.items()
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in parser_ast IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in parser_fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in parser_ast IR:\n  " + "\n  ".join(indirect[:10])

    # AT-SHD-05: 0 stack recursion (strictly acyclic call graph across all parser_ast functions).
    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & parser_fns.keys()
        for nm, body in parser_fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"AT-SHD-05 FAIL: recursion in parser_ast IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(parser_fns)


def check_planted_faults() -> int:
    orig_parser = PARSER_SRC.read_text(encoding="utf-8")
    orig_test = PROG.read_text(encoding="utf-8")
    mutations: list[tuple[str, str, str]] = [
        (
            "broken_cve_40393_128_fields",
            "if ((f_cnt => int64) >= ps.lim.max_struct_fields)",
            "if ((f_cnt => int64) >= 1000i64)",
        ),
        (
            "broken_depth_64_cap",
            "pass ((depth => int64) > max_ast_depth);",
            "pass ((depth => int64) > 1000i64);",
        ),
        (
            "broken_import_cycle_check",
            "if (color[existing => int64] == 1i32)",
            "if (false)",
        ),
        (
            "broken_var_private_reject",
            'else if (string_equals(snm, "private")) {\n'
            '                    drop parse_err(ps, diags, DiagCode.EShdUnsupported, st.span, "var<private> is not supported in NpkSL v1");',
            'else if (string_equals(snm, "private")) {\n'
            '                    aspace = AddressSpace.Function;',
        ),
        (
            "broken_static_if_pruning",
            "            } else if (!br.val) {\n"
            "                m.decls[di].pruned = true;",
            "            } else if (!br.val) {\n"
            "                m.decls[di].pruned = false;",
        ),
    ]

    def run_mutant(item: tuple[str, str, str], root_tmp: Path) -> None:
        name, target, repl = item
        assert target in orig_parser, f"mutant {name}: target snippet not found in parser_ast.npk"
        mroot = root_tmp / name
        (mroot / "src/contracts").mkdir(parents=True)
        (mroot / "src/frontend").mkdir(parents=True)
        (mroot / "tests/wp05_parser_ast").mkdir(parents=True)
        shutil.copy2(AST_TYPES_SRC, mroot / "src/contracts/ast_types.npk")
        shutil.copy2(LEXER_SRC, mroot / "src/frontend/lexer_wgsl.npk")
        (mroot / "src/frontend/parser_ast.npk").write_text(orig_parser.replace(target, repl, 1), encoding="utf-8")
        mut_prog = mroot / "tests/wp05_parser_ast/wp05_parser_ast.npk"
        mut_prog.write_text(orig_test, encoding="utf-8")
        mut_out = root_tmp / f"out_{name}"
        res = subprocess.run(
            [str(BUILD_SH), "-o", str(mut_out), str(mut_prog)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"mutant {name} failed to build:\n{res.stdout}\n{res.stderr}"
        prefix = Path(res.stdout.strip())
        r0 = subprocess.run([f"{prefix}.O0"], capture_output=True, check=False)
        assert r0.returncode != 0, f"mutant {name}: -O0 test unexpectedly exited 0!"

    with tempfile.TemporaryDirectory(prefix="npkshader-wp05-mut-") as tmp:
        root_tmp = Path(tmp)
        with ThreadPoolExecutor(max_workers=len(mutations)) as pool:
            for _ in pool.map(lambda item: run_mutant(item, root_tmp), mutations):
                pass
    return len(mutations)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="npkshader-wp05-") as tmp:
        res = subprocess.run(
            [str(BUILD_SH), "-o", tmp, str(PROG)],
            text=True,
            capture_output=True,
            check=True,
        )
        prefix = Path(res.stdout.strip())
        for suffix in (".O0", ".O2"):
            r = subprocess.run([f"{prefix}{suffix}"], check=False)
            assert r.returncode == 0, f"{prefix.name}{suffix} exited {r.returncode}"

        n_funcs = check_parser_ir(Path(f"{prefix}.ll"))

        # Hardened NIKOS verification via scripts/verify_nikos.sh (fail-closed locally)
        rn = subprocess.run(
            [str(VERIFY_NIKOS_SH), f"{prefix}.ll"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert rn.returncode == 0, f"verify_nikos.sh failed:\n{rn.stdout}\n{rn.stderr}"
        if "SKIPPED" in rn.stdout:
            nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
        else:
            assert "The program is SAFE on this entry point" in rn.stdout, rn.stdout
            assert "0 errors, 0 unproven" in rn.stdout, rn.stdout
            safe_line = next(ln for ln in rn.stdout.splitlines() if "The program is SAFE" in ln)
            nikos_note = safe_line.split(":", 1)[1].strip()

    n_muts = check_planted_faults()
    print(
        f"WP-SHD-05 PASS (PORT-SHD-03, AT-SHD-04 & AT-SHD-05): non-recursive depth-64 parser + "
        f"CVE-2026-40393 128-field cap + multi-error recovery + @if pruning + DAG import resolver "
        f"({n_funcs} IR funcs, 0 floats/indirect/recursion, -O0/-O2 exit 0, "
        f"{n_muts}/{n_muts} planted faults caught, {nikos_note})"
    )


if __name__ == "__main__":
    main()
