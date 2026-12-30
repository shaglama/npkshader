#!/usr/bin/env python3
"""WP-SHD-24 (AT-SHD-20, AT-SHD-25): verifies src/sema_safety/{const_fold_q16,eval_ops,f32_exact}.npk.

  - 40,000 random pairs of f32 go through every operation of f32_exact.npk; Python's doubles give the same bits, and
    what a GPU may decide differently (NaN, infinity, subnormal numbers) is marked as not known.
  - 9,600 random expressions of constants (expressions.py) fold to the value Python works out from the language's rules,
    or stay as they are where they should. Folding a second time finds nothing.
  - The CPU kernels of folded modules draw the pixels those of the unfolded ones draw, bit for bit: for the shaders of
    WP-SHD-15 and WP-SHD-16, for the 48 random shaders of WP-SHD-17, and for 240 shaders whose colour shows every bit of
    a random expression. So a folded value is the runtime's value.
  - Folded modules as SPIR-V follow the emitter's rules, are no longer than before, and are valid where spirv-val is
    installed.
  - -O0 and -O2 agree on all of it; no float, indirect call or recursion in the IR; NIKOS proves both harnesses; seven
    planted faults are caught without spirv-val."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
for folder in ("wp11_emit_spirv", "wp15_cpu_kernel", "wp16_stdlib_ui", "wp24_const_fold"):
    sys.path.insert(0, str(ROOT / "tests" / folder))
import expressions  # noqa: E402
import spirv_rules  # noqa: E402
import wp11_emit_spirv as emitter  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
import wp16_stdlib_ui as stdlib  # noqa: E402

PROG = ROOT / "tests/wp24_const_fold/wp24_const_fold.npk"
RANDOM_SHADERS = ROOT / "tests/golden/fuzz/exact_49x27.zip"
SEEDS, PER_SEED, PAIRS = 40, 60, 40_000
VALUE_MODULES, VALUES = 4, 60


def run(binary: Path, *args: object) -> int:
    return subprocess.run([str(binary), *map(str, args)], check=False).returncode


# --- Exact arithmetic --------------------------------------------------------

RESULTS = ("add", "sub", "mul", "div", "sqrt", "trunc", "floor", "ceil", "round", "min", "max", "from_int", "order")


def expected(a: int, b: int) -> list[int | None]:
    e = expressions
    x, y = e.value(a), e.value(b)
    out: list[int | None] = [None] * 13
    if e.plain(a) and e.plain(b):
        for k, op in enumerate("+-*/"):
            out[k] = e.f32_binary(op, a, b)
        out[9], out[10] = e.pick(a, b, False), e.pick(a, b, True)
        out[12] = (x > y) - (x < y) + 1
    if e.plain(a):
        out[4] = a if x == 0 else e.rounded(math.sqrt(x), False) if x > 0 else None
        for k, how in ((5, math.trunc), (6, math.floor), (7, math.ceil), (8, round)):
            out[k] = e.whole(a, how)
    out[11] = e.rounded(float(e.signed(a)), True)
    return out


def check_arithmetic(binary: Path, work: Path) -> bytes:
    path = work / "f32.bin"
    assert run(binary, "f32", 2024, PAIRS, path) == 0
    data = path.read_bytes()
    known = [0] * 13
    for rec in struct.iter_unpack("<28I", data):
        got = [rec[3 + 2 * k] if rec[2 + 2 * k] else None for k in range(13)]
        want = expected(rec[0], rec[1])
        if got != want:
            k = next(k for k in range(13) if got[k] != want[k])
            raise AssertionError(f"f32 {RESULTS[k]} of {rec[0]:#x}, {rec[1]:#x}: got {got[k]}, expected {want[k]}")
        known = [n + (g is not None) for n, g in zip(known, got)]
    assert len(data) == PAIRS * 112 and min(known) > PAIRS // 3, known
    return data


# --- Expressions -------------------------------------------------------------


def check_expressions(binary: Path, work: Path) -> tuple[int, int]:
    def one(job: tuple[str, bool, int]) -> tuple[int, int]:
        mode, floats, seed = job
        source, want = expressions.program(seed, PER_SEED, floats)
        stem = work / f"{mode}{int(floats)}.{seed}"
        Path(f"{stem}.npksl").write_text(source)
        code = run(binary, "values", mode, f"{stem}.npksl", f"{stem}.txt")
        assert code == 0, f"{mode} seed {seed}: exit {code} {Path(f'{stem}.txt').read_text()[:200] if code == 3 else ''}"
        rows = Path(f"{stem}.txt").read_text().splitlines()
        assert len(rows) == len(want)
        for k, (row, words) in enumerate(zip(rows, want)):
            got = None if row == "left" else [int(w) & 0xFFFFFFFF for w in row.replace("splat", "").split()]
            if got and "splat" in row and words:
                got *= len(words)
            if got != words:
                show = lambda v: "left as it is" if v is None else " ".join(map(hex, v))  # noqa: E731
                raise AssertionError(f"{mode}, seed {seed}: {source.splitlines()[k]} gives {show(got)}, not {show(words)}")
        return len(want), sum(w is None for w in want)

    jobs = [(mode, floats, seed) for mode, floats in (("integers", False), ("gpu", True), ("gpu", False), ("cpu", False)) for seed in range(SEEDS)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(one, jobs))
    return sum(n for n, _ in counts), sum(n for _, n in counts)


# --- Back ends ---------------------------------------------------------------


def random_shaders(work: Path) -> tuple[list[Path], list[tuple[str, Path, float, bytes]]]:
    """The shaders of WP-SHD-17 and (name, shader, time, parameters) of their images."""
    work.mkdir()
    sources, jobs = [], []
    with zipfile.ZipFile(RANDOM_SHADERS) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".npksl"):
                sources.append(work / name)
                sources[-1].write_bytes(z.read(name))
            elif name.endswith(".rgba"):
                shader, k, time = name.removesuffix(".rgba").split(".", 2)
                jobs.append((name, work / f"{shader}.npksl", float(time), z.read(f"{shader}.{k}.params")))
    return sources, jobs


def check_kernels(binary: Path, driver: Path, work: Path) -> tuple[int, int, int]:
    """Images, and the characters of all kernels before and after."""
    work.mkdir()
    drawn, sizes = [], []
    rand, rand_jobs = random_shaders(work / "random")
    values = [work / f"values{k}.npksl" for k in range(VALUE_MODULES)]
    for k, path in enumerate(values):
        path.write_text(expressions.cpu_program(k, VALUES))
    sources = [*values, *kernels.SOURCES, *sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl")), *rand]
    for way, program in (("plain", driver), ("folded", binary)):
        texts = kernels.generate(program, work / way, sources)
        kernels.check_text(texts)
        table = [*kernels.KERNELS, *stdlib.KERNELS, *((s.stem, kernels.entry_points(texts[f"{s.stem}_cpu_fb"])[0], "X", [[]]) for s in rand),
                 *((path.stem, f"v{k}_{n}", "X", [[]]) for k, path in enumerate(values) for n in range(VALUES))]
        runner = emitter.build_o0(kernels.host_program(work / way, texts, table), work / f"{way}_runner")
        jobs = kernels.all_jobs(texts)
        first = len(kernels.KERNELS)
        jobs += [(f"{n}.{k}", first + at, 49, 27, 0.75, kernels.words(values)) for at, (n, _, _, sets) in enumerate(stdlib.KERNELS) for k, values in enumerate(sets)]
        first += len(stdlib.KERNELS)
        jobs += [(name, first + rand.index(source), 49, 27, time, params) for name, source, time, params in rand_jobs]
        first += len(rand)
        jobs += [(f"value{k}", first + k, 4, 1, 0.0, b"") for k in range(VALUE_MODULES * VALUES)]
        drawn.append(kernels.render(runner, work / f"{way}_images", jobs))
        sizes.append(sum(len(t) for n, t in texts.items() if n.endswith("_cpu_fb")))
    different = [n for n in drawn[0] if drawn[0][n] != drawn[1][n]]
    assert not different, f"folding changes the pixels of {len(different)} images: {different[:5]}"
    assert sizes[1] < sizes[0]
    return len(drawn[0]), *sizes


def check_spirv(binary: Path, work: Path) -> tuple[Path, int]:
    work.mkdir()
    rand, _ = random_shaders(work / "random")
    sources = [*emitter.CORPUS, *sorted(emitter.CASES.glob("*.npksl")), *rand]
    plain = {s.stem: (emitter.GOLDEN / f"{s.stem}.spv").stat().st_size for s in emitter.CORPUS}
    args = [x for s in sources for x in (s, work / f"{s.stem}.spv")]
    assert run(binary, "spv", *args) == 0
    for s in sources:
        data = (work / f"{s.stem}.spv").read_bytes()
        spirv_rules.check_module(data, "scalar", s.stem)
        assert len(data) <= plain.get(s.stem, len(data)), f"{s.stem}: longer after folding"
    return work, len(sources)


def spirv_val(directory: Path) -> str:
    tool = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val")
    if not tool:
        return "spirv-val SKIPPED (not installed)"
    loop = 'v="$1"; shift; for m; do o=$("$v" --target-env vulkan1.3 --scalar-block-layout "$m" 2>&1) || { echo "$m: $o"; exit 1; }; done'
    r = subprocess.run(["sh", "-c", loop, "sh", tool, *map(str, sorted(directory.glob("*.spv")))], text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stdout
    return "valid under spirv-val"


# --- Planted faults ----------------------------------------------------------

# (name, file, target, replacement)
FAULTS = [
    ("sticky_bit_lost", "f32_exact.npk", "bool:rest = sticky;", "bool:rest = false;"),
    ("infinity_folded", "f32_exact.npk", "if (raw is_zero(b)) { pass raw not_known(); }\n    uint32:sign", "if (raw is_zero(b)) { pass raw exactly(a); }\n    uint32:sign"),
    ("signed_order_of_u32", "eval_ops.npk", "bool:less = is (u) : ((raw u32_less(a, b)) != 0i32) : (a < b);\n    bool:more", "bool:less = (a < b);\n    bool:more"),
    ("select_the_other", "const_fold_q16.npk", "is (c.w[0i64] != 0i32) : ins.op2 : ins.op1", "is (c.w[0i64] != 0i32) : ins.op1 : ins.op2"),
    ("swizzle_one_on", "const_fold_q16.npk", "((k *% 2i64) =>! uint32)) & 3u32", "((k *% 2i64) =>! uint32)) & 1u32"),
    ("product_rounded_down", "eval_ops.npk", "(BinaryOp.Mul) { pass raw word(raw q16_mul(a, b)); }",
     "(BinaryOp.Mul) { pass raw word((((a => int64) *% (b => int64)) >> 16i64) =>! int32); }"),
    ("matrix_times_vector_transposed", "eval_ops.npk", "raw q16_dot(cols, l, k % rows, rows, r,", "raw q16_dot(cols, l, (k % rows) *% cols, 1i64, r,"),
]


def check_all(binary: Path, driver: Path, work: Path) -> tuple[bytes, tuple[int, int], tuple[int, int, int], tuple[Path, int]]:
    out = work / "out"
    out.mkdir()
    return check_arithmetic(binary, out), check_expressions(binary, out), check_kernels(binary, driver, work / "kernels"), check_spirv(binary, work / "spirv")


def caught(item: tuple[str, str, str, str], driver: Path, work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src/sema_safety" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp24_const_fold").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp24_const_fold")
    (copy / "src/sema_safety" / file).write_text(source.replace(target, repl), encoding="utf-8")
    try:
        binary = emitter.build_o0(copy / "tests/wp24_const_fold" / PROG.name, copy / "bin")
        assert run(binary) == 0, "the unit tests fail"
        check_all(binary, driver, copy)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:220]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp24-") as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        work = Path(tmp)
        driver = emitter.build_o0(kernels.PROG, work / "driver")
        faults = [pool.submit(caught, f, driver, work) for f in FAULTS]
        prefix = kernels.build(PROG, work / "bin")
        o0, o2 = Path(f"{prefix}.O0"), Path(f"{prefix}.O2")
        assert run(o0) == 0 and run(o2) == 0
        ll = Path(f"{prefix}.ll")
        nikos = pool.submit(emitter.check_nikos, kernels.without_unused_runtime(ll, work / "nikos"), "npk.wp24_const_fold.nikos_symbolic_fold_harness")
        for level in ("o0", "o2"):
            (work / level).mkdir()
        slow = pool.submit(check_all, o0, driver, work / "o0")
        data, (n_expr, n_left), (n_images, before, after), (spirv, n_spirv) = check_all(o2, driver, work / "o2")
        slow_data, *_, (slow_spirv, _) = slow.result()
        assert slow_data == data and all((slow_spirv / p.name).read_bytes() == p.read_bytes() for p in spirv.glob("*.spv")), "-O0 and -O2 fold differently"
        assert all((work / "o0/kernels/folded" / p.name).read_bytes() == p.read_bytes() for p in (work / "o2/kernels/folded").glob("*.npk")), "-O0 and -O2 write different kernels"
        val_note = spirv_val(spirv)
        n_fns = emitter.check_ir(ll, ("const_fold_q16", "eval_ops", "f32_exact"), 40)
        nikos_note = nikos.result()
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP24_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-24 PASS (AT-SHD-20, AT-SHD-25): {PAIRS} f32 pairs through {len(RESULTS)} exact operations, {n_expr} random expressions fold to the right words "
        f"({n_left} left to the GPU), {n_images} images of folded CPU kernels equal the unfolded ones ({100 - 100 * after // before}% less kernel text), "
        f"{n_spirv} folded SPIR-V modules follow the rules, {val_note}, {n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, "
        f"{len(messages)}/{len(FAULTS)} planted faults caught, {nikos_note}"
    )


if __name__ == "__main__":
    main()
