#!/usr/bin/env python3
"""WP-SHD-10 (PORT-SHD-05, AT-SHD-11 & AT-SHD-22): Verifies src/sema_safety/layout_solver.npk:
  - Compiles & runs tests/wp10_layout_solver/wp10_layout_solver.npk via scripts/build.sh
    at -O0 and -O2 (exit 0);
  - Verifies zero floats, zero indirect calls, and ZERO stack recursion in layout_solver IR;
  - Runs hardened scripts/verify_nikos.sh on BOTH concrete nikos_proof_harness AND full
    symbolic nikos_symbolic_layout_harness (SAFE, 0 errors, 0 unproven; skipped out loud only
    when NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners);
  - Runs 6 planted-fault mutation controls against copies of layout_solver.npk."""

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
PROG = ROOT / "tests/wp10_layout_solver/wp10_layout_solver.npk"
LAYOUT_SRC = ROOT / "src/sema_safety/layout_solver.npk"
IR_SRC = ROOT / "src/contracts/shader_ir.npk"
AST_TYPES_SRC = ROOT / "src/contracts/ast_types.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')


def check_layout_ir(ll_path: Path) -> int:
    text = ll_path.read_text(encoding="utf-8")
    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    fns = {k: v for k, v in all_fns.items() if k.startswith("npk.layout_solver.") and ".vt." not in k}
    assert len(fns) >= 12, f"expected >=12 functions in layout_solver IR, found {len(fns)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in fns.items()
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in layout_solver IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in layout_solver IR:\n  " + "\n  ".join(indirect[:10])

    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & fns.keys()
        for nm, body in fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"recursion in layout_solver IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(fns)


def check_planted_faults() -> int:
    orig_src = LAYOUT_SRC.read_text(encoding="utf-8")
    orig_test = PROG.read_text(encoding="utf-8")
    mutations: list[tuple[str, str, str]] = [
        (
            "broken_vec3_std430_align",
            "int64:al = is (n == 1i64) : 4i64 : (is (n == 2i64) : 8i64 : 16i64);",
            "int64:al = is (n == 1i64) : 4i64 : (is (n == 2i64) : 8i64 : 12i64);",
        ),
        (
            "broken_std140_array_stride",
            "int64:al = is (mode == LayoutMode.Std140) : (raw align_up_bytes(elem_align, 16i64)) : elem_align;",
            "int64:al = elem_align;",
        ),
        (
            "broken_std140_mat2x2_stride",
            "if (mode == LayoutMode.Std140) {\n        // std140 rounds matrix column stride & alignment up to 16 bytes (vec4)!\n        pass MatrixLayout{ align_bytes: 16i64, matrix_stride: 16i64, size_bytes: c * 16i64 };\n    }",
            "if (false) {\n        pass MatrixLayout{ align_bytes: 16i64, matrix_stride: 16i64, size_bytes: c * 16i64 };\n    }",
        ),
        (
            "broken_std140_nested_struct_align",
            "int64:s_al = is (mode == LayoutMode.Std140) : (raw align_up_bytes(max_al, 16i64)) : max_al;",
            "int64:s_al = max_al;",
        ),
        (
            "broken_push_constant_cap_check",
            "pass (size_bytes <= cap_bytes);",
            "pass (size_bytes <= 1024i64);",
        ),
        (
            "broken_atomic_in_uniform_check",
            "if (gtl.has_atomic && (g.space != AddressSpace.StorageReadWrite)) {",
            "if (false) {",
        ),
    ]

    def run_mutant(item: tuple[str, str, str], root_tmp: Path) -> None:
        name, target, repl = item
        assert target in orig_src, f"mutant {name}: target snippet not found in layout_solver.npk"
        mroot = root_tmp / name
        (mroot / "src/contracts").mkdir(parents=True)
        (mroot / "src/sema_safety").mkdir(parents=True)
        (mroot / "tests/wp10_layout_solver").mkdir(parents=True)
        shutil.copy2(AST_TYPES_SRC, mroot / "src/contracts/ast_types.npk")
        shutil.copy2(IR_SRC, mroot / "src/contracts/shader_ir.npk")
        (mroot / "src/sema_safety/layout_solver.npk").write_text(
            orig_src.replace(target, repl, 1), encoding="utf-8"
        )
        mut_prog = mroot / "tests/wp10_layout_solver/wp10_layout_solver.npk"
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

    with tempfile.TemporaryDirectory(prefix="npkshader-wp10-mut-") as tmp:
        root_tmp = Path(tmp)
        with ThreadPoolExecutor(max_workers=len(mutations)) as pool:
            for _ in pool.map(lambda item: run_mutant(item, root_tmp), mutations):
                pass
    return len(mutations)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="npkshader-wp10-") as tmp:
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

        n_funcs = check_layout_ir(Path(f"{prefix}.ll"))

        rn1 = subprocess.run(
            [str(VERIFY_NIKOS_SH), f"{prefix}.ll"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert rn1.returncode == 0, f"verify_nikos.sh (concrete) failed:\n{rn1.stdout}\n{rn1.stderr}"
        if "SKIPPED" in rn1.stdout:
            nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
        else:
            assert "The program is SAFE on this entry point" in rn1.stdout, rn1.stdout
            assert "0 errors, 0 unproven" in rn1.stdout, rn1.stdout
            rn2 = subprocess.run(
                [str(VERIFY_NIKOS_SH), f"{prefix}.ll", "npk.wp10_layout_solver.nikos_symbolic_layout_harness"],
                text=True,
                capture_output=True,
                check=False,
            )
            assert rn2.returncode == 0, f"verify_nikos.sh (symbolic) failed:\n{rn2.stdout}\n{rn2.stderr}"
            assert "The program is SAFE on this entry point" in rn2.stdout, rn2.stdout
            assert "0 errors, 0 unproven" in rn2.stdout, rn2.stdout
            sym_line = next(ln for ln in rn2.stdout.splitlines() if "The program is SAFE" in ln)
            nikos_note = f"concrete + symbolic {sym_line.split(':', 1)[1].strip()}"

    n_muts = check_planted_faults()
    print(
        f"WP-SHD-10 PASS (PORT-SHD-05, AT-SHD-11 & AT-SHD-22): scalar/std430/std140 layout solver + "
        f"Vk1.4 256B / Vk1.3 128B push-constant & @gui_fragment 1024B caps ({n_funcs} IR funcs, "
        f"0 floats/indirect/recursion, -O0/-O2 exit 0, {n_muts}/{n_muts} planted faults caught, {nikos_note})"
    )


if __name__ == "__main__":
    main()
