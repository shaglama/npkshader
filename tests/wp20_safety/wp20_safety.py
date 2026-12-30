#!/usr/bin/env python3
"""WP-SHD-20, Tier 0 half (AT-SHD-07, AT-SHD-08, AT-SHD-22, CVE-2026-40393): what the compiler refuses so that no shader
hangs a GPU, leaves values undefined or overruns a table.

tests/test_safety_passes_cve.npk, at -O0 and -O2, compiles about 90 programs through the driver: each one that must be
refused, with its code and message, beside the largest or plainest one that is still fine. The faults planted here are
each a check left out, and every one is caught. What the passes make of a shader on a GPU is
tests/test_safety_lavapipe.npk, once `npkvulkan` exists."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "tests/test_safety_passes_cve.npk"

# (name, file, target, replacement, the cases that may catch it)
FAULTS = [
    ("divergence_ignored", "sema_safety/uniformity_loops.npk", "    if (cf_is_nonuniform && (raw builtin_requires_uniform_cf(bf))) { pass false; }", "", (2, 3, 4, 5, 6, 7, 8, 11, 12, 13)),
    ("trips_not_added_up", "sema_safety/uniformity_loops.npk", "            if (tot > budget) {", "            if (false) {", (31, 32, 35, 36)),
    ("fields_not_counted", "frontend/parser_ast.npk", "if ((f_cnt => int64) >= ps.lim.max_struct_fields) {", "if (false) {", (41, 42)),
    ("push_constants_unchecked", "sema_safety/layout_solver.npk", "    pass (size_bytes <= cap_bytes);", "    pass true;", (47, 49)),
    ("imports_stop_early", "frontend/parser_ast.npk", "        max_steps = max_steps +% sources.modules[src].source.len +% 2i64;\n", "        max_steps = max_steps +% 1000i64;\n", (63,)),
]


def caught(item: tuple, work: Path) -> str:
    name, file, target, repl, cases = item
    source = (ROOT / "src" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests").mkdir()
    shutil.copy2(PROG, copy / "tests")
    (copy / "src" / file).write_text(source.replace(target, repl), encoding="utf-8")
    code = subprocess.run([str(emitter.build_o0(copy / "tests" / PROG.name, copy / "bin"))], check=False).returncode
    assert code in cases, f"planted fault {name}: exit {code}, not one of {cases}"
    return name


def main() -> None:
    assert not sys.argv[1:], __doc__
    cases = len(re.findall(r"\{ pass \d+i32; \}", PROG.read_text()))
    with tempfile.TemporaryDirectory(prefix="npkshader-wp20-") as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        work = Path(tmp)
        faults = [pool.submit(caught, item, work) for item in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        for level in ("O0", "O2"):
            code = subprocess.run([f"{prefix}.{level}"], check=False).returncode
            assert code == 0, f"-{level}: case {code} of {PROG.name}"
        names = [f.result() for f in faults]
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("test_safety_passes_cve",), 8)
    print(
        f"WP-SHD-20 Tier 0 PASS (AT-SHD-07, AT-SHD-08, AT-SHD-22): {cases} cases of uniformity, loop bounds and caps, each at its limit and one past it, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(names)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
