#!/usr/bin/env python3
"""WP-SHD-30 (AT-SHD-27): how fast the compiler, its editor check and the CPU kernels are, on one core at -O2.

    python3 tests/wp30_bench/wp30_bench.py            compares with what roadmap/PERF-BASELINE.md records for this CPU
    python3 tests/wp30_bench/wp30_bench.py --record   measures and writes that section anew

  - The 40 shaders of the corpus and src/api_cli/stdlib_ui are compiled to SPIR-V, *_refl.npk and *_cpu_fb.npk again and
    again; every figure is the fastest of many rounds, which a busy machine disturbs least.
  - The UI shaders as one module (287 lines) through `check_npksl_diagnostics`.
  - Each UI kernel on a target of 256 by 256, compiled and in the interpreter (which draws 32 by 32).
  - A piece of work that never changes is measured with them. What is compared is the time in units of that, so that a
    slower clock or a busy neighbour is not taken for a slower compiler. More than 1.5 times the recorded figure fails.

A CPU without a section, such as most hosted runners, gets its figures printed and nothing to fail on."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / f"tests/{d}") for d in ("wp11_emit_spirv", "wp15_cpu_kernel", "wp16_stdlib_ui", "wp24_const_fold")]
import wp11_emit_spirv as emitter  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
import wp16_stdlib_ui as stdlib  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = ROOT / "tests/bench_compile_throughput.npk"
RUNTIME_DRIVER = ROOT / "tests/wp15_cpu_kernel/wp15_cpu_kernel.npk"
BASELINE = ROOT / "roadmap/PERF-BASELINE.md"
STDLIB = [ROOT / f"src/api_cli/stdlib_ui/{name}.npksl" for name, _, _, _ in stdlib.KERNELS]
SLOWER = 1.5
# The targets of AT-SHD-27, for the figures recorded on the reference machine, the first section of the file.
LINES_PER_SECOND, RECHECK_MS = 50_000, 5.0


def build(program: Path, out: Path) -> Path:
    r = subprocess.run([str(emitter.BUILD_SH), "-o", str(out), str(program)], text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stderr
    return Path(r.stdout.strip())


def kernel_program(work: Path) -> Path:
    texts = kernels.generate(emitter.build_o0(RUNTIME_DRIVER, work / "driver"), work / "k", STDLIB)
    imports, calls = ['use "./q16_rt.npk".{EShdKernelSpan};'], ""
    for no, (name, entry, _, _) in enumerate(stdlib.KERNELS):
        host = re.search(rf"^pub func:{entry}_params_to_q16 = \w+\((\w+):p\)", texts[f"{name}_refl"], re.M)[1]
        imports += [f'use "./{name}_cpu_fb.npk".{{eval_{entry}_tile_q16}};', f'use "./{name}_refl.npk".{{{entry}_params_to_q16, {host}}};']
        calls += (f"    if (which == {no}i32) {{ relay eval_{entry}_tile_q16(dst, stride, 0i32, 0i32, SIDE, SIDE, SIDE, SIDE, t, "
                  f"raw {entry}_params_to_q16((pb.ptr =>! {host}->)[0i64])); }}\n")
    failsafe = kernels.PROG.read_text()
    failsafe = re.sub(r"        \(EShd.*\n", "", failsafe[failsafe.index("func:failsafe"):]).replace("        (*) ", "        (EShdKernelSpan)    { exit 6i32; },\n        (*) ")
    program = work / "k/kernels.npk"
    program.write_text((HERE / "kernels.npk.in").read_text().replace("@IMPORTS@", "\n".join(imports)).replace("@CALLS@", calls).replace("@FAILSAFE@", failsafe))
    return program


class Bench:
    def __init__(self, work: Path) -> None:
        self.work = work
        with ThreadPoolExecutor(2) as pool:
            compiler, runner = pool.submit(build, BENCH, work / "bench"), pool.submit(lambda: build(kernel_program(work), work / "kernels"))
            self.bench, self.kernels = f"{compiler.result()}.O2", f"{runner.result()}.O2"
        for level in ("O0", "O2"):
            assert subprocess.run([self.bench[:-2] + level], check=False).returncode == 0, f"-{level}: the small round failed"
        self.module = work / "ui.npksl"
        self.module.write_text("".join(p.read_text() for p in STDLIB))
        self.params = []
        for name, _, _, sets in stdlib.KERNELS:
            self.params.append(work / f"{name}.params")
            self.params[-1].write_bytes(kernels.words(sets[0]))

    def measure(self, rounds: int) -> dict[str, float]:
        """Figures in nanoseconds; `lines` is the number of lines behind `compile`."""
        out = self.work / "out.txt"
        r = subprocess.run([self.bench, str(rounds), str(out), *map(str, emitter.CORPUS), str(self.module)], check=False)
        assert r.returncode == 0, f"{BENCH.name}: exit {r.returncode}"
        rows = {n: tuple(map(int, rest)) for n, *rest in map(str.split, out.read_text().splitlines())}
        r = subprocess.run([self.kernels, str(max(3, rounds // 4)), str(out), *map(str, self.params)], check=False)
        assert r.returncode == 0, f"kernels: exit {r.returncode}"
        corpus = [rows[p.stem] for p in emitter.CORPUS]
        found = {"calibration": rows["calibration"][1], "lines": sum(c[0] for c in corpus), "compile": sum(c[1] for c in corpus),
                 "recheck_lines": rows["ui"][0], "recheck": rows["ui"][2]}
        for (name, _, _, _), line in zip(stdlib.KERNELS, out.read_text().splitlines()):
            found[f"kernel {name}"] = round(int(line) / 65536, 1)
            found[f"interpreter {name}"] = rows[name][3]
        return found


def cpu() -> str:
    found = re.search(r"^model name\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.M)
    return found[1].strip() if found else "unknown CPU"


def section(found: dict[str, float]) -> str:
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    pins = (ROOT / ".github/ci/pins.env").read_text()
    rows = [("Compile: SPIR-V, `*_refl.npk`, `*_cpu_fb.npk`", f"{found['lines'] / found['compile'] * 1e9:,.0f} lines/s", f"{found['compile'] / 1e6:.1f} ms for the 40 shaders, {found['lines']} lines"),
            (f"`check_npksl_diagnostics`, {found['recheck_lines']} lines", f"{found['recheck'] / 1e6:.1f} ms", "the five UI shaders as one module")]
    rows += [(f"`{name}`", f"{found[f'kernel {name}']:.0f} ns per pixel", f"interpreted: {found[f'interpreter {name}']:,} ns") for name, _, _, _ in stdlib.KERNELS]
    table = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    return f"""## {cpu()}

- Measured {datetime.date.today()}, one core of {os.cpu_count()}, governor {governor.read_text().strip() if governor.is_file() else 'not exposed (virtual machine)'}, `-O2`
- Compiler: `npkc` at commit `{re.search('NITPICK_COMMIT=(.*)', pins)[1]}`, LLVM {re.search('llvm *= *"(.*?)"', (ROOT / 'nitpick.toml').read_text())[1]}

| What | Figure | |
| :--- | ---: | :--- |
{table}

<!-- {json.dumps(found)} -->
"""


def recorded() -> dict[str, dict[str, float]]:
    text = BASELINE.read_text() if BASELINE.is_file() else ""
    return {m[1]: json.loads(m[2]) for m in re.finditer(r"^## (.+?)$(?:(?!^## ).)*?<!-- (\{.*?\}) -->", text, re.M | re.S)}


def slower(now: dict[str, float], then: dict[str, float]) -> list[str]:
    unit = now["calibration"] / then["calibration"]
    return [f"{k}: {now[k] / unit / then[k]:.2f} times the recorded time" for k in then if k not in ("calibration", "lines", "recheck_lines") and now[k] / unit > SLOWER * then[k]]


def main() -> None:
    assert sys.argv[1:] in ([], ["--record"]), __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp30-") as tmp:
        bench = Bench(Path(tmp))
        best = bench.measure(20)
        old = recorded().get(cpu())
        # A round that something else disturbed is measured again, before it is called slow.
        for _ in range(9 if sys.argv[1:] else 5):
            if not sys.argv[1:] and (not old or not slower(best, old)):
                break
            best = {k: min(v, more) for (k, v), more in zip(best.items(), bench.measure(20).values())}
    speed, recheck = best["lines"] / best["compile"] * 1e9, best["recheck"] / 1e6
    figures = (f"{speed:,.0f} lines/s, {recheck:.1f} ms to check {best['recheck_lines']} lines, "
               + ", ".join(f"{n} {best[f'kernel {n}']:.0f}" for n, _, _, _ in stdlib.KERNELS) + " ns per pixel")
    if sys.argv[1:]:
        text = BASELINE.read_text()
        new = section(best)
        text = re.sub(rf"^## {re.escape(cpu())}$.*?(?=^## |\Z)", lambda _: new + "\n", text, flags=re.M | re.S) if old else text.rstrip("\n") + "\n\n" + new
        BASELINE.write_text(text.rstrip("\n") + "\n")
        print(f"recorded for {cpu()}: {figures}")
        return
    if old:
        wrong = slower(best, old)
        assert not wrong, f"slower than roadmap/PERF-BASELINE.md records for this CPU: {'; '.join(wrong)}"
    reference = next(iter(recorded().values()), None)
    assert reference, "roadmap/PERF-BASELINE.md has no figures: run this with --record on the reference machine"
    assert reference["lines"] / reference["compile"] * 1e9 >= LINES_PER_SECOND and reference["recheck"] / 1e6 < RECHECK_MS, (
        f"AT-SHD-27: the recorded figures miss the targets of {LINES_PER_SECOND:,} lines/s and {RECHECK_MS} ms")
    note = f"no figure above {SLOWER} times the recorded one" if old else f"no figures recorded for {cpu()}"
    print(f"WP-SHD-30 PASS (AT-SHD-27): {figures}; {note}")


if __name__ == "__main__":
    main()
