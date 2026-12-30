#!/usr/bin/env python3
"""WP-SHD-17 (AT-SHD-23): runs the fuzzer tests/test_darthshader_ast_ir_fuzz.npk, whose header says what it does.

  - 10,000 seeds, 50,000 programs: valid ones from every stage, mutated text, mutated syntax trees, and IR mutated
    with and without respect for types. No trap, no refusal without a diagnostic, no invalid IR after a pass, every
    valid program compiled. The first 1,000 seeds run at -O0 too, with the same counts.
  - Where spirv-val is installed, every SPIR-V module the compiler gave out is valid for Vulkan 1.3.
  - language_rules.txt: programs that break one rule each, with the line and the message they get.
  - 40 random @gui_fragment shaders as one module: the CPU kernels compile unedited, and draw the same whole and in
    tiles, at -O0 and -O2.
  - tests/golden/fuzz/exact_49x27.zip: 48 random shaders of whole numbers, their parameters, and their images from
    lavapipe (Mesa), rendered once from the SPIR-V this repository emits. The CPU kernels give the same pixels, bit
    for bit: each shader shows a checksum of all its variables, so a wrong value anywhere shows.
  - Planted faults in copies of the compiler are caught.

A failure names a seed; `test_darthshader_ast_ir_fuzz fuzz REPORT SEED 1 0 x` repeats it and writes the program to
REPORT. (A mutant is made from that program and the seed; when the generator changes, the seeds mean other programs.)"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/wp11_emit_spirv"), str(ROOT / "tests/wp15_cpu_kernel")]
from wp11_emit_spirv import build_o0  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402

PROG = ROOT / "tests/test_darthshader_ast_ir_fuzz.npk"
RULES = ROOT / "tests/wp17_fuzz/language_rules.txt"
EXACT = ROOT / "tests/golden/fuzz/exact_49x27.zip"
CORPUS = [str(p) for d in ("tests/corpus", "src/api_cli/stdlib_ui", "tests/wp11_emit_spirv/cases", "tests/wp15_cpu_kernel/cases") for p in sorted((ROOT / d).glob("*.npksl"))]
KINDS = ("valid", "text", "syntax", "typed", "hostile")
SEEDS, BATCH, SEEDS_O0 = 10_000, 100, 1_000
CORES = os.cpu_count() or 4


# --- The fuzzer --------------------------------------------------------------


def run_seeds(binary: Path, work: Path, first: int, count: int, every: int = 0) -> tuple[int, str]:
    report = work / f"{first}.{count}.txt"
    r = subprocess.run([str(binary), "fuzz", str(report), str(first), str(count), str(every), f"{work}/{first}.", *CORPUS], check=False)
    return r.returncode, report.read_text(errors="replace") if report.is_file() else ""


def batch(binary: Path, work: Path, first: int, count: int, spirv_val: str | None) -> tuple[list[int], int]:
    """Runs a batch and validates what it compiled. Returns the counts (compiled, refused per kind) and the modules validated."""
    out = work / f"batch{first}"
    out.mkdir()
    code, report = run_seeds(binary, out, first, count, 1 if spirv_val else 0)
    if code not in (0, 1):
        low, high = 0, count                                  # it trapped: find the seed
        while high - low > 1:
            mid = (low + high) // 2
            if run_seeds(binary, out, first + low, mid - low)[0] in (0, 1):
                low = mid
            else:
                high = mid
        raise AssertionError(f"seed {first + low}: the compiler trapped (exit {run_seeds(binary, out, first + low, 1)[0]})")
    assert code == 0, f"{report.splitlines()[0]} (codes are in test_darthshader_ast_ir_fuzz.npk)"
    modules = sorted(out.glob("*.spv"))
    if modules:
        # One shell for the batch: starting thousands of processes from here would take longer than their work.
        loop = 'v="$1"; shift; for m; do o=$("$v" --target-env vulkan1.3 --scalar-block-layout "$m" 2>&1) || { echo "$m: $o"; exit 1; }; done'
        r = subprocess.run(["sh", "-c", loop, "sh", str(spirv_val), *(m.name for m in modules)], text=True, capture_output=True, check=False, cwd=out)
        assert r.returncode == 0, f"spirv-val: seed.kind {r.stdout.split('.', 1)[-1].strip()}"
    shutil.rmtree(out)
    return [int(x) for x in report.split()], len(modules)


def fuzz(binary: Path, work: Path, seeds: int, spirv_val: str | None, workers: int) -> tuple[list[int], int]:
    work.mkdir()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda first: batch(binary, work, first, min(BATCH, seeds - first), spirv_val), range(0, seeds, BATCH)))
    return [sum(column) for column in zip(*(counts for counts, _ in results))], sum(n for _, n in results)


# --- Rules -------------------------------------------------------------------


def read_rules() -> list[tuple[str, str]]:
    return [(head.strip(), body.strip() + "\n") for head, body in re.findall(r"^//! ([^\n]*)\n(.*?)(?=^//! |\Z)", RULES.read_text(), re.M | re.S)]


def check_rules(binary: Path, work: Path) -> int:
    work.mkdir()
    rules = read_rules()
    files = []
    for k, (_, source) in enumerate(rules):
        files.append(work / f"{k}.npksl")
        files[-1].write_text(source)
    r = subprocess.run([str(binary), "check", str(work / "report"), *map(str, files)], check=False)
    assert r.returncode == 0, f"check exited {r.returncode}"
    said = (work / "report").read_text().splitlines()
    wrong = [f"{source}  expected: {want}\n  got:      {got}" for (want, source), got in zip(rules, said) if want != got]
    assert len(said) == len(rules) and not wrong, f"{len(wrong)} rules of {RULES.name} differ, the first:\n{wrong[0]}"
    return len(rules)


# --- Kernels of random shaders -----------------------------------------------


def check_random_kernels(binary: Path, driver: Path, work: Path) -> int:
    """Compiles 40 random shaders as one kernel module and draws them."""
    work.mkdir()
    source = work / "random.npksl"
    r = subprocess.run([str(binary), "kernels", "40", str(source)], check=False)
    assert r.returncode == 0, f"kernels exited {r.returncode}"
    texts = kernels.generate(driver, work / "k", [source])
    kernels.check_text(texts)
    entries = kernels.entry_points(texts["random_cpu_fb"])
    assert len(entries) == 40, entries
    table = [("random", e, "C", [[]]) for e in entries]
    runner = kernels.build(kernels.host_program(work / "k", texts, table), work / "runner")
    kernels.check_kernel_ir(Path(f"{runner}.ll"), len(entries))
    sizes = {n: int(b) for n, b in re.findall(r"^pub fixed int64:P(\d+)_BYTES = (\d+)i64;$", texts["random_refl"], re.M)}
    jobs = [(f"{e}.{w}x{h}", k, w, h, 0.5, kernels.words([.25 + n * .125 for n in range(sizes.get(e[1:], 4) // 4)])) for k, e in enumerate(entries) for w, h in ((17, 9),)]
    images = [kernels.render(Path(f"{runner}.{level}"), work / level, jobs) for level in ("O0", "O2")]
    assert images[0] == images[1], "random kernels draw different pixels at -O0 and -O2"
    return len(entries)


def check_exact(driver: Path, work: Path) -> int:
    work.mkdir()
    with zipfile.ZipFile(EXACT) as z:
        files = {n: z.read(n) for n in z.namelist()}
    sources = []
    for name in sorted(n for n in files if n.endswith(".npksl")):
        sources.append(work / name)
        sources[-1].write_bytes(files[name])
    texts = kernels.generate(driver, work / "k", sources)
    table = [(s.stem, kernels.entry_points(texts[f"{s.stem}_cpu_fb"])[0], "X", [[]]) for s in sources]
    runner = build_o0(kernels.host_program(work / "k", texts, table), work / "runner")
    jobs, want = [], {}
    for name, image in files.items():
        if name.endswith(".rgba"):
            shader, k, time = name.removesuffix(".rgba").split(".", 2)
            jobs.append((name, [s.stem for s in sources].index(shader), 49, 27, float(time), files[f"{shader}.{k}.params"]))
            want[name] = image
    got = kernels.render(runner, work / "images", jobs)
    for name, image in want.items():
        kernels.compare(name, "X", image, got[name], 49, 27)
    return len(want)


# --- Planted faults ----------------------------------------------------------

# (name, file, target, replacement)
FAULTS = [
    ("unused_operand_kept", "src/contracts/shader_ir.npk", "((has < 2i32) && (ins.op1.id != NO_IR_INST.id))", "false"),
    # Bad types make a bad module, which only spirv-val sees; tests/wp02_shader_ir has a test of the rule itself.
    ("builtins_not_checked", "src/contracts/shader_ir.npk", "if (!(raw verify_builtin_types(ins.builtin_fn, ec,", "if (false && !(raw verify_builtin_types(ins.builtin_fn, ec,"),
    ("latch_marks_loop", "src/sema_safety/uniformity_loops.npk", "if ((cont_to_hdr[rb] >= 0i32) && ((cont_to_hdr[rb] => int64) == t0_rel)) {", "if (false) {"),
    ("break_leaves_loop", "src/sema_safety/typechecker.npk", "cont_blk: NO_IR_BLOCK, merge_blk: b_merge, is_switch: true,",
     "cont_blk: NO_IR_BLOCK, merge_blk: is (tc.loops.count > 0i64) : tc.loops[0i64].merge_blk : b_merge, is_switch: true,"),
    ("refused_in_silence", "src/sema_safety/typechecker.npk", 'drop tc_err(tc, diags, DiagCode.EShdType, asc.span, "switch has two cases for the same value");', "tc.had_type_err = true;"),
    ("add_for_sub", "src/backends/emit_cpu_simd_fb.npk", 'infix_into(w, name, " -% ", raw typed(w, a), b)', 'infix_into(w, name, " +% ", raw typed(w, a), b)'),
]


def caught(item: tuple[str, str, str, str], work: Path, spirv_val: str | None) -> str:
    name, file, target, repl = item
    source = (ROOT / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    shutil.copytree(ROOT / "tests/fuzz", copy / "tests/fuzz")
    shutil.copytree(ROOT / "tests/wp15_cpu_kernel", copy / "tests/wp15_cpu_kernel")
    shutil.copy2(PROG, copy / "tests")
    (copy / file).write_text(source.replace(target, repl), encoding="utf-8")
    try:
        if file.startswith("src/backends"):
            check_exact(build_o0(copy / "tests/wp15_cpu_kernel" / kernels.PROG.name, copy / "driver"), copy / "exact")
        else:
            binary = build_o0(copy / "tests" / PROG.name, copy / "bin")
            check_rules(binary, copy / "rules")
            fuzz(binary, copy / "seeds", 400, spirv_val, 2)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    spirv_val = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val")
    with tempfile.TemporaryDirectory(prefix="npkshader-wp17-") as tmp, ThreadPoolExecutor(max_workers=min(6, CORES)) as pool:
        work = Path(tmp)
        faults = [pool.submit(caught, f, work, spirv_val) for f in FAULTS if spirv_val or f[0] != "builtins_not_checked"]
        driver = build_o0(kernels.PROG, work / "driver")
        exact = pool.submit(check_exact, driver, work / "exact")
        o0 = build_o0(PROG, work / "bin", optimized=True)
        o2 = o0.with_name("m.O2")
        n_rules = check_rules(o2, work / "rules")
        assert check_rules(o0, work / "rules_o0") == n_rules
        n_kernels = pool.submit(check_random_kernels, o2, driver, work / "random")
        slow = pool.submit(fuzz, o0, work / "seeds_o0", SEEDS_O0, None, 2)
        counts, validated = fuzz(o2, work / "seeds", SEEDS, spirv_val, CORES)
        assert slow.result()[0] == fuzz(o2, work / "seeds_o2", SEEDS_O0, None, CORES)[0], "-O0 and -O2 disagree on what compiles"
        assert counts[0] == SEEDS and counts[1] == 0 and sum(counts) == 5 * SEEDS
        n_exact, n_random = exact.result(), n_kernels.result()
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP17_FLAGS", ""):
        print("\n".join(messages))
    kinds = ", ".join(f"{k} {counts[2 * n]}/{SEEDS}" for n, k in enumerate(KINDS))
    print(
        f"WP-SHD-17 PASS (AT-SHD-23): {sum(counts)} programs with 0 traps, 0 silent refusals and valid IR after every pass (compiled: {kinds}), "
        + (f"{validated} modules valid under spirv-val" if spirv_val else "spirv-val SKIPPED (not installed)")
        + f", {n_rules} language rules, {n_random} random CPU kernels compile and draw the same at -O0 and -O2, {n_exact} random images equal lavapipe's exactly, "
        f"{len(messages)}/{len(faults)} planted faults caught"
    )


if __name__ == "__main__":
    main()
