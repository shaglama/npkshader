#!/usr/bin/env python3
"""WP-SHD-28 (AT-SHD-20): the same sources and options give the same bytes.

tests/test_reproducible_aot_builds.npk compiles modules that import each other from source tables in six orders, and
each of the 40 shaders of the corpus and of src/api_cli/stdlib_ui from a table of all of them in three orders, with
memory filled with something else each time. The hashes it writes of every output are the same when it is built at -O0
and at -O2, run a second time, and run with the files in another order.

(That `npkshaderc` writes the same files at -O0 and -O2, and `--check` agrees, is in tests/wp19_cli.)"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "tests/test_reproducible_aot_builds.npk"
WHAT = {10: "a table of modules is refused", 11: "the modules do not compile", 12: "a table of modules is refused",
        13: "the order of the table shows", 14: "the order of the table shows in debug information", 15: "a missing module compiles",
        16: "a message changes", 20: "a shader does not compile", 21: "the order of the table shows", 22: "the order of the table shows",
        23: "debug information changes the host or the kernel module", 24: "the order of the table shows in debug information"}


def run(binary: Path, out: Path, files: list[Path]) -> dict[str, str]:
    code = subprocess.run([str(binary), str(out), *map(str, files)], check=False).returncode
    assert code == 0, f"exit {code}: {WHAT.get(code, 'a trap')}"
    return dict(line.split(" ", 1) for line in out.read_text().splitlines())


# (name, file, target, replacement)
FAULTS = [
    ("modules_in_table_order", "sema_safety/typechecker.npk", "        int32:slot = prog.topo_order[ti];\n", """        int32:slot = prog.topo_order[ti];
        if ((ti > 0i64) && ((ti +% 2i64) < tn)) {
            int32:next = prog.topo_order[ti +% 1i64];
            if (prog.src_module_indices[slot => int64] > prog.src_module_indices[next => int64]) {
                prog.topo_order[ti +% 1i64] = slot;
                prog.topo_order[ti] = next;
                slot = next;
            }
        }
"""),
    ("first_name_of_the_table", "backends/emit_spirv_1_6.npk", "push_name(@str, sources.modules[file].name)", "push_name(@str, sources.modules[0i64].name)"),
]


def caught(item: tuple[str, str, str, str], work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests").mkdir()
    shutil.copy2(PROG, copy / "tests")
    (copy / "src" / file).write_text(source.replace(target, repl), encoding="utf-8")
    code = subprocess.run([str(emitter.build_o0(copy / "tests" / PROG.name, copy / "bin"))], check=False).returncode
    assert code in WHAT, f"planted fault {name}: exit {code}"
    return f"{name}: {WHAT[code]}"


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp28-") as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        work = Path(tmp)
        faults = [pool.submit(caught, item, work) for item in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        files = list(emitter.CORPUS)
        jobs = [(".O0", files), (".O2", files), (".O2", files[::-1])]
        runs = [pool.submit(run, Path(prefix + level), work / f"{k}.txt", order) for k, (level, order) in enumerate(jobs)]
        first, *others = [r.result() for r in runs]
        assert len(first) == len(files) == 40, f"{len(first)} of {len(files)} shaders"
        for k, other in enumerate(others):
            wrong = [n for n in first if first[n] != other.get(n)]
            assert not wrong, f"{('-O0 and -O2', 'the order of the files')[k]}: {wrong[:5]} differ"
        messages = [f.result() for f in faults]
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("test_reproducible_aot_builds",), 8)
    print(
        f"WP-SHD-28 PASS (AT-SHD-20): 4 modules in 6 orders and {len(first)} shaders in 3 orders of the source table give the same bundles, SPIR-V, "
        f"host, kernel and constant modules, with and without debug information, at -O0 and -O2, {n_fns} IR funcs with 0 floats/indirect/recursion, "
        f"{len(messages)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
