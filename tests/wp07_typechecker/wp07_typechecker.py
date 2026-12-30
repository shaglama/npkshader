#!/usr/bin/env python3
"""WP-SHD-07 (PORT-SHD-04, AT-SHD-06): Verifies src/sema_safety/typechecker.npk:
  - Compiles & runs tests/wp07_typechecker/wp07_typechecker.npk via scripts/build.sh at -O0
    and -O2 against ALL 35 corpus shaders (8v/12f/10c/5g), verifying zero-implicit-conversion
    rejections, closed Section-2.1 built-in table, call-graph cycle & depth-16 checks,
    direct + transitive @gui_fragment purity (AT-SHD-06), multi-module @if lowering, and
    end-to-end execution through WP-SHD-07 -> WP-SHD-08 -> WP-SHD-09 -> verify_ir_module -> WP-SHD-10;
  - Verifies zero floats, zero indirect calls, and ZERO stack recursion in typechecker IR;
  - Runs hardened scripts/verify_nikos.sh on BOTH concrete nikos_proof_harness AND full
    symbolic nikos_symbolic_typechecker_harness (SAFE, 0 errors, 0 unproven; skipped out loud
    only when NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners);
  - Runs 6 parallel planted-fault mutation controls against copies of typechecker.npk."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/build.sh"
VERIFY_NIKOS_SH = ROOT / "scripts/verify_nikos.sh"
PROG = ROOT / "tests/wp07_typechecker/wp07_typechecker.npk"
CORPUS_DIR = ROOT / "tests/corpus"
TC_SRC = ROOT / "src/sema_safety/typechecker.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')


def ordered_corpus_paths(cdir: Path) -> list[str]:
    v = sorted(cdir.glob("v*.npksl"))
    fr = sorted(cdir.glob("f*.npksl"))
    c = sorted(cdir.glob("c*.npksl"))
    g = sorted(cdir.glob("g*.npksl"))
    paths = [str(p) for p in (*v, *fr, *c, *g)]
    assert len(paths) == 35, f"expected 35 corpus shaders, found {len(paths)}"
    return paths


def check_typechecker_ir(ll_path: Path) -> int:
    text = ll_path.read_text(encoding="utf-8")
    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    fns = {k: v for k, v in all_fns.items() if k.startswith("npk.typechecker.") and ".vt." not in k}
    assert len(fns) >= 18, f"expected >=18 functions in typechecker IR, found {len(fns)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in fns.items()
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in typechecker IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in typechecker IR:\n  " + "\n  ".join(indirect[:10])

    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & fns.keys()
        for nm, body in fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"recursion in typechecker IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(fns)


def check_planted_faults(corpus_args: list[str]) -> int:
    orig_src = TC_SRC.read_text(encoding="utf-8")
    mutations: list[tuple[str, str, str]] = [
        (
            "broken_transitive_gui_purity",
            "else if ((ins.op == IrOp.BuiltinCall) && (!(raw builtin_allowed_in_gui_fragment(ins.builtin_fn)))) {",
            "else if (false) {",
        ),
        (
            "broken_direct_recursion_gate",
            'if (callee == fi) {\n                        drop tc_err(tc, diags, DiagCode.EShdRecursion, ins.span, "direct recursion is forbidden in NpkSL");',
            'if (callee == fi) {\n                        // planted fault: drop direct recursion diagnostic',
        ),
        (
            "broken_call_depth_16_gate",
            'if ((nd => int64) > tc.lim.max_call_depth) {\n                    drop tc_err(tc, diags, DiagCode.EShdRecursion, cspan[k], "call graph depth exceeds max_call_depth (16)");',
            'if (false) {\n                    drop tc_err(tc, diags, DiagCode.EShdRecursion, cspan[k], "call graph depth exceeds max_call_depth (16)");',
        ),
        (
            "broken_discard_stage_gate",
            "if ((blk.term_kind == IrTermKind.TermDiscard) && ((sm & (~STAGE_BIT_FRAGMENT)) != 0u32)) {",
            "if (false) {",
        ),
        (
            "broken_flat_int_frag_gate",
            "&& (imode != InterpMode.Flat)) {",
            "&& false) {",
        ),
        (
            "broken_wg_invocations_cap",
            "if (!(raw check_wg_invocations(x64, y64, z64, tc.lim.max_workgroup_invocations))) {",
            "if (false) {",
        ),
    ]

    def run_mutant(item: tuple[str, str, str], root_tmp: Path) -> None:
        name, target, repl = item
        assert target in orig_src, f"mutant {name}: target snippet not found in typechecker.npk"
        mroot = root_tmp / name
        shutil.copytree(ROOT / "src", mroot / "src")
        (mroot / "tests/wp07_typechecker").mkdir(parents=True)
        shutil.copy2(PROG, mroot / "tests/wp07_typechecker/wp07_typechecker.npk")
        (mroot / "src/sema_safety/typechecker.npk").write_text(orig_src.replace(target, repl, 1), encoding="utf-8")
        mut_prog = mroot / "tests/wp07_typechecker/wp07_typechecker.npk"
        mut_out = root_tmp / f"out_{name}"
        res = subprocess.run(
            [str(BUILD_SH), "-o", str(mut_out), str(mut_prog)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"mutant {name} failed to build:\n{res.stdout}\n{res.stderr}"
        prefix = Path(res.stdout.strip())
        r0 = subprocess.run([f"{prefix}.O0", *corpus_args], capture_output=True, check=False)
        assert r0.returncode != 0, f"mutant {name}: -O0 test unexpectedly exited 0!"

    with tempfile.TemporaryDirectory(prefix="npkshader-wp07-mut-") as tmp:
        root_tmp = Path(tmp)
        with ThreadPoolExecutor(max_workers=len(mutations)) as pool:
            for _ in pool.map(lambda item: run_mutant(item, root_tmp), mutations):
                pass
    return len(mutations)


def main() -> None:
    corpus_args = ordered_corpus_paths(CORPUS_DIR)
    with tempfile.TemporaryDirectory(prefix="npkshader-wp07-") as tmp:
        res = subprocess.run(
            [str(BUILD_SH), "-o", tmp, str(PROG)],
            text=True,
            capture_output=True,
            check=True,
        )
        prefix = Path(res.stdout.strip())
        for suffix in (".O0", ".O2"):
            r = subprocess.run([f"{prefix}{suffix}", *corpus_args], check=False)
            assert r.returncode == 0, f"{prefix.name}{suffix} exited {r.returncode}"

        n_funcs = check_typechecker_ir(Path(f"{prefix}.ll"))

        with ThreadPoolExecutor(max_workers=2) as npool:
            f1 = npool.submit(
                subprocess.run,
                [str(VERIFY_NIKOS_SH), f"{prefix}.ll"],
                text=True,
                capture_output=True,
                check=False,
            )
            f2 = npool.submit(
                subprocess.run,
                [str(VERIFY_NIKOS_SH), f"{prefix}.ll", "npk.wp07_typechecker.nikos_symbolic_typechecker_harness"],
                text=True,
                capture_output=True,
                check=False,
            )
            rn1 = f1.result()
            rn2 = f2.result()
        assert rn1.returncode == 0, f"verify_nikos.sh (concrete) failed:\n{rn1.stdout}\n{rn1.stderr}"
        if "SKIPPED" in rn1.stdout:
            nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
        else:
            assert "The program is SAFE on this entry point" in rn1.stdout, rn1.stdout
            assert "0 errors, 0 unproven" in rn1.stdout, rn1.stdout
            assert rn2.returncode == 0, f"verify_nikos.sh (symbolic) failed:\n{rn2.stdout}\n{rn2.stderr}"
            assert "The program is SAFE on this entry point" in rn2.stdout, rn2.stdout
            assert "0 errors, 0 unproven" in rn2.stdout, rn2.stdout
            sym_line = next(ln for ln in rn2.stdout.splitlines() if "The program is SAFE" in ln)
            nikos_note = f"concrete + symbolic {sym_line.split(':', 1)[1].strip()}"

    n_muts = check_planted_faults(corpus_args)
    print(
        f"WP-SHD-07 PASS (PORT-SHD-04, AT-SHD-06): zero-implicit-cast typechecker + closed built-ins + "
        f"call-graph cycle/depth-16 + transitive @gui_fragment purity + 35/35 corpus end-to-end "
        f"(WP07->WP08->WP09->WP10, {n_funcs} IR funcs, 0 floats/indirect/recursion, -O0/-O2 exit 0, "
        f"{n_muts}/{n_muts} planted faults caught, {nikos_note})"
    )


if __name__ == "__main__":
    main()
