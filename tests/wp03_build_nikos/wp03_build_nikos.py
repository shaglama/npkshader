#!/usr/bin/env python3
"""WP-SHD-03 (AT-SHD-03): Verifies the out-of-tree --extra-picky=no-wildx builder
(scripts/build.sh), static zero-libc -O0/-O2 ELFs, Phase-0 seed contract & roadmap
counts format (scripts/verify_seed.sh), fail-closed NIKOS gate (scripts/verify_nikos.sh),
full symbolic NIKOS SAFE proof of all four Phase-0 safety functions, and 6 planted-fault
mutation controls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/build.sh"
VERIFY_SEED_SH = ROOT / "scripts/verify_seed.sh"
VERIFY_NIKOS_SH = ROOT / "scripts/verify_nikos.sh"
SEED_SRC = ROOT / "src/seed/npkshader_seed.npk"
AST_TYPES_SRC = ROOT / "src/contracts/ast_types.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')
RECONCILE_RE = re.compile(
    r"\] (\w+): (?:NIKOS safe on the harness|Phase-0 NIKOS counts): (\d+) checks, (\d+) ok, (\d+) unreachable"
)

PT_DYNAMIC = 2
PT_INTERP = 3


def check_static_elf64(path: Path) -> None:
    """Assert `path` is a 64-bit x86_64 static ELF with zero PT_INTERP and zero PT_DYNAMIC."""
    data = path.read_bytes()
    assert len(data) >= 64, f"{path.name}: too small to be ELF64 ({len(data)} bytes)"
    assert data[:4] == b"\x7fELF", f"{path.name}: bad ELF magic"
    assert data[4] == 2, f"{path.name}: expected ELFCLASS64, got {data[4]}"
    assert data[5] == 1, f"{path.name}: expected little-endian ELF, got {data[5]}"
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    assert e_type == 2, f"{path.name}: expected ET_EXEC (2), got {e_type}"
    assert e_machine == 62, f"{path.name}: expected EM_X86_64 (62), got {e_machine}"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    assert e_phnum > 0, f"{path.name}: no ELF program headers"
    for idx in range(e_phnum):
        p_type = struct.unpack_from("<I", data, e_phoff + idx * e_phentsize)[0]
        assert p_type != PT_INTERP, f"{path.name}: has PT_INTERP (not static!)"
        assert p_type != PT_DYNAMIC, f"{path.name}: has PT_DYNAMIC (not static!)"


def check_seed_ir(ll_path: Path, tc: dict) -> int:
    text = ll_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for i, key in enumerate(("datalayout", "triple")):
        want = f'target {key} = "{tc[key]}"'
        assert lines[i].strip() == want, f"IR target {key} mismatch: {lines[i]!r} != {want!r}"

    all_fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    seed_fns = {k: v for k, v in all_fns.items() if k.startswith("npk.npkshader_seed.") and ".vt." not in k}
    expected_syms = {
        "npk.npkshader_seed.clamp_shader_array_index",
        "npk.npkshader_seed.sanitize_wgsl_sdiv_i32",
        "npk.npkshader_seed.place_vector_member",
        "npk.npkshader_seed.verify_shader_safety_node",
        "npk.npkshader_seed.nikos_proof_harness",
        "npk.npkshader_seed.nikos_symbolic_seed_harness",
    }
    missing = expected_syms - seed_fns.keys()
    assert not missing, f"missing expected seed functions in IR: {sorted(missing)}"

    floats = [
        f"{nm}: {ln.strip()}"
        for nm, body in seed_fns.items()
        for ln in body.splitlines()
        if FLOAT_RE.search(ln)
    ]
    assert not floats, "floating-point ops in npkshader_seed IR:\n  " + "\n  ".join(floats[:10])

    indirect = [
        f"{nm}: {ln.strip()}"
        for nm, body in seed_fns.items()
        for ln in body.splitlines()
        if INDIRECT_RE.search(ln)
    ]
    assert not indirect, "indirect calls in npkshader_seed IR:\n  " + "\n  ".join(indirect[:10])

    graph = {
        nm: {a or b for a, b in NAME_RE.findall(body)} & seed_fns.keys()
        for nm, body in seed_fns.items()
    }
    for root_fn in graph:
        seen: set[str] = set()
        todo = list(graph[root_fn])
        while todo:
            cur = todo.pop()
            assert cur != root_fn, f"recursion in npkshader_seed IR involving {root_fn}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(seed_fns)


def check_build_sh(tc: dict) -> int:
    # 1. Standard out-of-tree build with -o
    with tempfile.TemporaryDirectory(prefix="npkshader-wp03-build-") as tmp:
        out_dir = Path(tmp) / "out"
        res = subprocess.run(
            [str(BUILD_SH), "-o", str(out_dir), str(SEED_SRC)],
            text=True,
            capture_output=True,
            check=True,
        )
        prefix = Path(res.stdout.strip())
        assert prefix == out_dir / "npkshader_seed", f"unexpected build prefix: {prefix}"
        ll = Path(f"{prefix}.ll")
        o2_ll = Path(f"{prefix}.O2.ll")
        oblig = Path(f"{prefix}.obligations")
        o0 = Path(f"{prefix}.O0")
        o2 = Path(f"{prefix}.O2")
        for p in (ll, o2_ll, o0, o2):
            assert p.is_file(), f"missing build output: {p}"
        assert oblig.is_dir(), f"missing obligations dir: {oblig}"
        smt_files = list(oblig.glob("*.smt2"))
        assert smt_files, f"expected .smt2 proof obligations in {oblig}"

        n_funcs = check_seed_ir(ll, tc)
        check_static_elf64(o0)
        check_static_elf64(o2)

        r0 = subprocess.run([str(o0)], capture_output=True, text=True, check=False)
        r2 = subprocess.run([str(o2)], capture_output=True, text=True, check=False)
        assert r0.returncode == 0 and r2.returncode == 0, f"-O0={r0.returncode}, -O2={r2.returncode}"
        assert r0.stdout == r2.stdout and r0.stderr == r2.stderr, "-O0/-O2 output mismatch"

        # 2. --ir-only emits IR & obligations without linking binaries
        ir_dir = Path(tmp) / "ir_only"
        res_ir = subprocess.run(
            [str(BUILD_SH), "--ir-only", "-o", str(ir_dir), str(SEED_SRC)],
            text=True,
            capture_output=True,
            check=True,
        )
        ir_prefix = Path(res_ir.stdout.strip())
        assert Path(f"{ir_prefix}.ll").is_file()
        assert Path(f"{ir_prefix}.obligations").is_dir()
        assert not Path(f"{ir_prefix}.O0").exists()
        assert not Path(f"{ir_prefix}.O2").exists()

    # 3. Default invocation (no -o, no source) creates out-of-tree temp dir outside repo
    res_def = subprocess.run(
        [str(BUILD_SH), "--ir-only"],
        text=True,
        capture_output=True,
        check=True,
    )
    def_prefix = Path(res_def.stdout.strip())
    try:
        assert not def_prefix.resolve().is_relative_to(ROOT.resolve()), f"default build landed in-tree: {def_prefix}"
        assert Path(f"{def_prefix}.ll").is_file()
    finally:
        shutil.rmtree(def_prefix.parent, ignore_errors=True)

    # 4. Negative controls: in-tree output dir refused (without creating it!), bad file refused
    in_tree_target = ROOT / "wp03_forbidden_in_tree_out"
    assert not in_tree_target.exists()
    bad_dir = subprocess.run(
        [str(BUILD_SH), "--ir-only", "-o", str(in_tree_target), str(SEED_SRC)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert bad_dir.returncode != 0, "build.sh accepted an in-tree output directory!"
    assert "outside" in (bad_dir.stdout + bad_dir.stderr).lower(), bad_dir.stderr
    assert not in_tree_target.exists(), "build.sh created forbidden in-tree directory!"

    bad_ext = subprocess.run(
        [str(BUILD_SH), "--ir-only", str(ROOT / "nitpick.toml")],
        text=True,
        capture_output=True,
        check=False,
    )
    assert bad_ext.returncode != 0, "build.sh accepted a non-.npk file!"

    bad_missing = subprocess.run(
        [str(BUILD_SH), "--ir-only", str(ROOT / "src/seed/does_not_exist.npk")],
        text=True,
        capture_output=True,
        check=False,
    )
    assert bad_missing.returncode != 0, "build.sh accepted a missing source file!"
    return n_funcs


def check_fail_closed_when_no_nikos() -> None:
    no_nikos_env = {
        **os.environ,
        "IKOS_PP": "/nonexistent/ikos-pp",
        "IKOS_ANALYZER": "/nonexistent/ikos-analyzer",
        "NPKSHADER_ALLOW_NO_NIKOS": "0",
    }
    r1 = subprocess.run(
        [str(VERIFY_SEED_SH), "--require-nikos"],
        text=True,
        capture_output=True,
        env=no_nikos_env,
        check=False,
    )
    assert r1.returncode != 0, "verify_seed.sh --require-nikos did not fail closed without IKOS!"

    r2 = subprocess.run(
        [str(VERIFY_NIKOS_SH), str(SEED_SRC)],
        text=True,
        capture_output=True,
        env=no_nikos_env,
        check=False,
    )
    assert r2.returncode != 0, "verify_nikos.sh did not fail closed without IKOS when ALLOW_NO_NIKOS=0!"

    allow_env = {**no_nikos_env, "NPKSHADER_ALLOW_NO_NIKOS": "1"}
    r3 = subprocess.run(
        [str(VERIFY_NIKOS_SH), str(SEED_SRC)],
        text=True,
        capture_output=True,
        env=allow_env,
        check=False,
    )
    assert r3.returncode == 0 and "SKIPPED" in r3.stdout, f"verify_nikos.sh allow-skip failed: {r3.stdout} {r3.stderr}"


def check_planted_faults(has_nikos: bool) -> int:
    orig = SEED_SRC.read_text(encoding="utf-8")
    mutations: list[tuple[str, str, str, bool]] = [
        (
            "broken_negative_clamp",
            "if (raw_idx <= 0i64) { pass 0u32; }",
            "if (raw_idx <= (0i64 - 9999i64)) { pass 0u32; }",
            False,
        ),
        (
            "broken_sdiv_zero_guard",
            "    if (r64 == 0i64) { pass lhs; }\n"
            "    int64:i32_min64 = (0i64 - 2147483647i64) - 1i64;\n"
            "    if ((l64 == i32_min64) && (r64 == (0i64 - 1i64))) { pass lhs; }\n"
            "    if (r64 > 0i64) {\n"
            "        int64:qpos = l64 / r64;\n"
            "        pass (qpos =>! int32);\n"
            "    }\n"
            "    if (r64 < 0i64) {\n"
            "        int64:qneg = l64 / r64;\n"
            "        pass (qneg =>! int32);\n"
            "    }\n"
            "    pass lhs;",
            "    int64:quot = l64 / r64;\n    pass (quot =>! int32);",
            True,  # Also must fail symbolic NIKOS!
        ),
        (
            "broken_sdiv_int32_min",
            "    int64:i32_min64 = (0i64 - 2147483647i64) - 1i64;\n"
            "    if ((l64 == i32_min64) && (r64 == (0i64 - 1i64))) { pass lhs; }\n"
            "    if (r64 > 0i64) {\n"
            "        int64:qpos = l64 / r64;\n"
            "        pass (qpos =>! int32);\n"
            "    }\n"
            "    if (r64 < 0i64) {\n"
            "        int64:qneg = l64 / r64;\n"
            "        pass (qneg =>! int32);\n"
            "    }",
            "    pass (lhs / rhs);",
            False,
        ),
        (
            "broken_hlsl_cbuffer_bump",
            "int64:eff_off = is ((row_rem + byte_sz) > 16i64) : (ac + (16i64 - row_rem)) : ac;",
            "int64:eff_off = ac;",
            False,
        ),
        (
            "broken_uniformity_gate",
            "if (is_collective_op && (!cf_is_uniform)) { pass false; }",
            "if (false) { pass false; }",
            False,
        ),
        (
            "broken_cve_40393_field_cap",
            "if ((struct_field_cnt < 0i64) || (struct_field_cnt > 128i64)) { pass false; }",
            "if (struct_field_cnt < 0i64) { pass false; }",
            False,
        ),
    ]

    def run_mutant(item: tuple[str, str, str, bool], root_tmp: Path) -> None:
        name, target, repl, check_nikos_fail = item
        assert target in orig, f"mutant {name}: target snippet not found in seed"
        mroot = root_tmp / name
        (mroot / "contracts").mkdir(parents=True)
        (mroot / "seed").mkdir()
        shutil.copy2(AST_TYPES_SRC, mroot / "contracts/ast_types.npk")
        mut_src = mroot / "seed/npkshader_seed.npk"
        mut_src.write_text(orig.replace(target, repl, 1), encoding="utf-8")
        mut_out = root_tmp / f"out_{name}"
        res = subprocess.run(
            [str(BUILD_SH), "-o", str(mut_out), str(mut_src)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"mutant {name} failed to build:\n{res.stdout}\n{res.stderr}"
        prefix = Path(res.stdout.strip())
        r0 = subprocess.run([f"{prefix}.O0"], capture_output=True, check=False)
        assert r0.returncode != 0, f"mutant {name}: -O0 harness unexpectedly exited 0!"
        if check_nikos_fail and has_nikos:
            rn = subprocess.run(
                [
                    str(VERIFY_NIKOS_SH),
                    f"{prefix}.ll",
                    "npk.npkshader_seed.nikos_symbolic_seed_harness",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            assert rn.returncode != 0, f"mutant {name}: symbolic NIKOS unexpectedly passed!"

    with tempfile.TemporaryDirectory(prefix="npkshader-wp03-mut-") as tmp:
        root_tmp = Path(tmp)
        with ThreadPoolExecutor(max_workers=len(mutations)) as pool:
            for _ in pool.map(lambda item: run_mutant(item, root_tmp), mutations):
                pass
    return len(mutations)


def main() -> None:
    manifest = tomllib.loads((ROOT / "nitpick.toml").read_text(encoding="utf-8"))
    tc = manifest["toolchain"]

    n_funcs = check_build_sh(tc)
    check_fail_closed_when_no_nikos()

    def resolve_nikos(env_key: str, default_name: str) -> str:
        if env_key in os.environ:
            return shutil.which(os.environ[env_key]) or ""
        return shutil.which(default_name) or str(Path.home() / ".local/bin" / default_name)

    ikos_pp = resolve_nikos("IKOS_PP", "ikos-pp")
    ikos_an = resolve_nikos("IKOS_ANALYZER", "ikos-analyzer")
    has_nikos = bool(ikos_pp and ikos_an and os.access(ikos_pp, os.X_OK) and os.access(ikos_an, os.X_OK))

    if not has_nikos:
        if os.environ.get("NPKSHADER_ALLOW_NO_NIKOS") != "1":
            sys.exit("WP-SHD-03 FAIL: ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners)")
        r_seed = subprocess.run([str(VERIFY_SEED_SH)], text=True, capture_output=True, check=True)
        assert "PASS WITHOUT NIKOS" in r_seed.stdout, r_seed.stdout
        nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
    else:
        r_seed = subprocess.run([str(VERIFY_SEED_SH), "--require-nikos"], text=True, capture_output=True, check=True)
        assert "The program is SAFE on this entry point" in r_seed.stdout, r_seed.stdout
        assert RECONCILE_RE.search(r_seed.stdout), f"reconcile.py regex did not match verify_seed.sh output:\n{r_seed.stdout}"

        r_sym = subprocess.run(
            [str(VERIFY_NIKOS_SH), str(SEED_SRC), "npk.npkshader_seed.nikos_symbolic_seed_harness"],
            text=True,
            capture_output=True,
            check=True,
        )
        assert "The program is SAFE on this entry point" in r_sym.stdout, r_sym.stdout
        assert "0 errors, 0 unproven" in r_sym.stdout, r_sym.stdout
        sym_line = next(ln for ln in r_sym.stdout.splitlines() if "The program is SAFE" in ln)
        nikos_note = f"symbolic {sym_line.split(':', 1)[1].strip()}"

    n_muts = check_planted_faults(has_nikos)
    print(
        f"WP-SHD-03 PASS (AT-SHD-03): out-of-tree build.sh + static ELF64 (-O0 == -O2) + "
        f"{n_funcs} seed IR funcs (0 floats/indirect/recursion) + fail-closed NIKOS + "
        f"{n_muts}/{n_muts} planted faults caught + {nikos_note}"
    )


if __name__ == "__main__":
    main()
