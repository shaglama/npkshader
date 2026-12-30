#!/usr/bin/env python3
"""WP-SHD-34 (PORT-SHD-15, AT-SHD-26; AT-SHD-09 and AT-SHD-10 at Tier 0): the interpreter of @gui_fragment IR, src/backends/interp_q16.npk.

  - It writes the bytes of the compiled kernels: for the ten @gui_fragment shaders of the corpus and src/api_cli/stdlib_ui
    and the test shaders of wp15, with every parameter set, for 200 random shaders of the fuzzer, and for the random
    shaders whose lavapipe images are in tests/golden/fuzz. The kernels are built at -O0 and at -O2, and so is it.
  - Its own test program checks indices, divisors, shifts and conversions out of range against section 2.2 of the
    blueprint, and what arguments are refused.
  - Planted faults are caught."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / f"tests/{d}") for d in ("wp11_emit_spirv", "wp15_cpu_kernel", "wp16_stdlib_ui", "wp24_const_fold")]
import wp11_emit_spirv as emitter  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
import wp16_stdlib_ui as stdlib  # noqa: E402
import wp24_const_fold as folder  # noqa: E402

PROG = ROOT / "tests/test_interp_kernel_bitexact.npk"
FUZZER = ROOT / "tests/test_darthshader_ast_ir_fuzz.npk"
RANDOM, PER_MODULE, FIRST = 200, 40, 1000
STDLIB = sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl"))


class Drawing:
    """What there is to draw: the kernels as wp15 numbers them, the jobs, and the shader and entry point of each."""

    def __init__(self, fuzzer: Path, driver: Path, work: Path) -> None:
        work.mkdir()
        rand, rand_jobs = folder.random_shaders(work / "golden")
        many = [work / f"random{first}.npksl" for first in range(FIRST, FIRST + RANDOM, PER_MODULE)]
        for k, path in enumerate(many):
            r = subprocess.run([str(fuzzer), "kernels", str(PER_MODULE), str(path), str(FIRST + k * PER_MODULE)], check=False)
            assert r.returncode == 0, f"kernels exited {r.returncode}"
        sources = [*kernels.SOURCES, *STDLIB, *rand, *many]
        self.path = {s.stem: s for s in sources}
        # The kernels as the driver of the compiler makes them, folded; `kernel.ir` is what they come from.
        texts = kernels.generate(driver, work / "k", sources)
        entry = {s.stem: kernels.entry_points(texts[f"{s.stem}_cpu_fb"]) for s in (*rand, *many)}
        random = [(s.stem, e) for s in many for e in entry[s.stem]]
        assert len({e for _, e in random}) == RANDOM
        self.table = [*kernels.KERNELS, *stdlib.KERNELS, *((s.stem, entry[s.stem][0], "X", [[]]) for s in rand), *((s, e, "C", [[]]) for s, e in random)]
        self.table = [(s, e or kernels.entry_points(texts[f"{s}_cpu_fb"])[0], c, p) for s, e, c, p in self.table]
        self.jobs = kernels.all_jobs(texts)
        first = len(kernels.KERNELS)
        for at, (name, _, _, sets) in enumerate(stdlib.KERNELS):
            self.jobs += [(f"{name}.{k}.{w}x{h}", first + at, w, h, 0.75, kernels.words(v)) for k, v in enumerate(sets) for w, h in ((64, 64), (13, 7))]
        first += len(stdlib.KERNELS)
        self.jobs += [(name, first + rand.index(source), 49, 27, time, params) for name, source, time, params in rand_jobs]
        first += len(rand)
        sizes = {n: int(b) for n, b in re.findall(r"^pub fixed int64:P(\d+)_BYTES = (\d+)i64;$", "".join(texts[f"{s.stem}_refl"] for s in many), re.M)}
        self.jobs += [(f"{e}.{w}x{h}", first + k, w, h, 0.5, kernels.words([.25 + n * .125 for n in range(sizes.get(e[1:], 4) // 4)]))
                      for k, (_, e) in enumerate(random) for w, h in ((64, 64), (13, 7))]
        self.runner = kernels.host_program(work / "k", texts, self.table)

    def interpret(self, binary: Path, out: Path) -> dict[str, bytes]:
        """The same images from the interpreter, which draws each once more in tiles itself."""
        out.mkdir()
        by_source: dict[str, list[str]] = {}
        for name, no, w, h, t, data in self.jobs:
            (out / f"{name}.params").write_bytes(data)
            by_source.setdefault(self.table[no][0], []).extend([self.table[no][1], str(w), str(h), str(int(t * 65536)), str(out / f"{name}.params"), str(out / f"{name}.bgra")])

        def draw(item: tuple[str, list[str]]) -> None:
            code = subprocess.run([str(binary), "draw", str(self.path[item[0]]), *item[1]], check=False).returncode
            assert code == 0, f"{binary.name}: {item[0]}: exit {code} (80: tiles differ from the whole image, over 90: an error or a trap)"

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(draw, by_source.items()))
        return {job[0]: (out / f"{job[0]}.bgra").read_bytes() for job in self.jobs}


def compare(want: dict[str, bytes], got: dict[str, bytes]) -> None:
    wrong = [n for n in want if want[n] != got[n]]
    if wrong:
        n = wrong[0]
        at = next(k for k in range(len(want[n])) if want[n][k] != got[n][k])
        raise AssertionError(f"{len(wrong)} of {len(want)} images differ from the kernels', the first: {n} at byte {at}: {got[n][at]}, not {want[n][at]}")


# (name, file, target, replacement)
FAULTS = [
    ("jump_left_out", "backends/interp_q16.npk", "(IrTermKind.TermBranch) { if (b.target0.id != next) {", "(IrTermKind.TermBranch) { if (b.target0.id == -9i32) {"),
    ("answer_not_kept", "backends/interp_q16.npk", "    pass raw consecutive(dst, n);\n};\n\n// --- Instructions", "    pass raw consecutive(to.answer, n);\n};\n\n// --- Instructions"),
    ("columns_for_rows", "backends/interp_q16.npk", "k % rows, rows, r, (k / rows) *% cols, 1i64);", "(k / rows) *% rows, 1i64, r, (k / rows) *% cols, 1i64);"),
    ("rows_upside_down", "backends/interp_q16.npk", "raw q16_pixel_centre(y0 +% row, rect_h);", "raw q16_pixel_centre(rect_h -% 1i32 -% y0 -% row, rect_h);"),
    ("index_unscaled", "backends/interp_q16.npk", "            if (words != 1i64) {", "            if (words > 4i64) {"),
    ("offset_forgotten", "backends/interp_q16.npk", "s.c = (offset +% k) =>! int32;", "s.c = k =>! int32;"),
]


def caught(item: tuple[str, str, str, str], drawing: Drawing, want: dict[str, bytes], work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests").mkdir()
    shutil.copy2(PROG, copy / "tests")
    (copy / "src" / file).write_text(source.replace(target, repl), encoding="utf-8")
    binary = emitter.build_o0(copy / "tests" / PROG.name, copy / "bin")
    code = subprocess.run([str(binary)], check=False).returncode
    if code != 0:
        return f"{name}: check {code}"
    try:
        compare(want, drawing.interpret(binary, copy / "images"))
    except AssertionError as why:
        return f"{name}: {why}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp34-") as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        work = Path(tmp)
        own = pool.submit(subprocess.run, [str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        fuzzer = pool.submit(emitter.build_o0, FUZZER, work / "fuzzer")
        driver = emitter.build_o0(ROOT / "tests/wp24_const_fold/wp24_const_fold.npk", work / "driver")
        drawing = Drawing(fuzzer.result(), driver, work / "drawing")
        runner = pool.submit(kernels.build, drawing.runner, work / "runner")
        built = own.result()
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        for level in ("O0", "O2"):
            code = subprocess.run([f"{prefix}.{level}"], check=False).returncode
            assert code == 0, f"-{level}: check {code} of {PROG.name}"
        want = [kernels.render(Path(f"{runner.result()}.{level}"), work / f"kernels_{level}", drawing.jobs) for level in ("O0", "O2")]
        assert want[0] == want[1], "the kernels draw different pixels at -O0 and -O2"
        for level in ("O0", "O2"):
            compare(want[1], drawing.interpret(Path(f"{prefix}.{level}"), work / f"interp_{level}"))
        messages = list(pool.map(lambda item: caught(item, drawing, want[1], work), FAULTS))
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("interp_q16", "test_interp_kernel_bitexact"), 30)
    print(
        f"WP-SHD-34 PASS (PORT-SHD-15, AT-SHD-26, AT-SHD-09 and AT-SHD-10 at Tier 0): {len(want[1])} images of {len(drawing.table)} @gui_fragment shaders, {RANDOM} of them "
        f"random, are the compiled kernels' byte for byte at -O0 and -O2, whole and in tiles; indices, divisors, shifts and conversions out of range give the values of "
        f"section 2.2; {n_fns} IR funcs with 0 floats/indirect/recursion, {len(messages)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
