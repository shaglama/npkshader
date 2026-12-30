#!/usr/bin/env python3
"""WP-SHD-15 (PORT-SHD-10, AT-SHD-17, Tier 0 part): verifies src/backends/emit_cpu_simd_fb.npk (the CPU kernel
of a `@gui_fragment` shader) and src/backends/cpu_range.npk (its `Q16.16` range warnings).

  - Builds wp15_cpu_kernel.npk with scripts/build.sh and runs it at -O0 and -O2: its unit tests (every range rule
    against the runtime with random operands, refusals, `deny`), then the kernel and range reports of every
    `@gui_fragment` source of the corpus, wp11, wp14 and cases/. The two builds must write identical text.
  - AT-SHD-17: compiles every kernel, unedited, with `npkc --extra-picky=no-wildx` as part of one host program
    (host/runner.npk.in), and scans it: no operator that can trap, no float, no recursion, no indirect call.
  - Runs that program at -O0 and -O2. The two agree on every pixel; tiles of any shape equal the whole; no byte
    outside a tile changes; spans outside the target or the buffer fail with EShdKernelSpan and write nothing.
  - Compares the pixels with tests/golden/cpu_fb/lavapipe_49x27.zip: the same shaders and parameters rendered once
    on Mesa's lavapipe from the SPIR-V this repository emits (`<entry>.<set>.<time>.rgba`, RGBA8, tightly packed).
    Classes A and B and their thresholds are those of blueprint section 2.5; class X is integer output and must be
    exact. WP-SHD-22 repeats the comparison live. A new case needs its images added to that archive. k06 needs none:
    it compares constructs that are easy to get wrong with plain ways to say the same, and must come out white.
  - Range reports equal the `//~` notes in cases/ and RANGES below, line by line, with nothing else reported.
  - Two kernels equal the goldens in tests/golden/cpu_fb. After a deliberate change:
        python3 tests/wp15_cpu_kernel/wp15_cpu_kernel.py --update-golden
  - The LLVM IR of the generator and the analysis has no float, no indirect call and no recursion; NIKOS proves
    both harnesses; planted faults in both are caught without the goldens."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/wp11_emit_spirv"), str(ROOT / "tests/wp14_npk_reflection"), str(ROOT / "tests/wp33_q16_rt")]
from wp11_emit_spirv import FLOAT_RE, FUNCTION_RE, INDIRECT_RE, NAME_RE, build_o0  # noqa: E402
from wp14_npk_reflection import without_unused_runtime  # noqa: E402
from wp33_q16_rt import TRAPPING_ADD_RE, TRAPPING_MUL_RE, TRAPPING_SUB_RE  # noqa: E402

HERE = ROOT / "tests/wp15_cpu_kernel"
PROG = HERE / "wp15_cpu_kernel.npk"
BACKENDS = ROOT / "src/backends"
GOLDEN = ROOT / "tests/golden/cpu_fb"
IMAGES = GOLDEN / "lavapipe_49x27.zip"
WIDTH, HEIGHT = 49, 27
SOURCES = [*sorted((ROOT / "tests/corpus").glob("g*.npksl")), *sorted((ROOT / "tests/wp11_emit_spirv/cases").glob("e1*_gui_*.npksl")),
           ROOT / "tests/wp14_npk_reflection/cases/r02_gui_params.npksl", *sorted((HERE / "cases").glob("*.npksl"))]
GOLDENS = ("g04_gui_bounded_loop_sdf_cpu_fb", "k01_control_flow_cpu_fb")
MODULES = ("emit_cpu_simd_fb", "cpu_range", "block_order", "word_layout", "text_out")

# Reports of the shaders that carry no `//~` notes: (line, text).
RANGES = {
    "g05_gui_class_c_out_of_range_hash": [(14, "can reach 67108864"), (16, "constant is 43758")],
    "e10_gui_params": [(9, "can reach 32768"), (9, "can reach -268435456 and 268435455"), (11, "can reach -65536 and 65535"),
                       (11, "can reach -1073741823 and 1073741824"), (12, "can reach -65536 and 65535")],
}

ORANGE = [.9, .4, .1, 1.]


def u(v: int) -> tuple[str, int]:
    return "I", v


def i(v: int) -> tuple[str, int]:
    return "i", v


def waves(n: int, shift: float = 0.0) -> list[float]:
    return [round(math.sin(k * 1.7 + shift) * 1.4, 3) for k in range(n)]


DECK = [*[.1, .9, .2, .3, .3, .1, .8, .4, .2, .5, .5, .9, .4, .2, .1, .7], .5, -.2, .3, .8, .1, .4, .1, .4, .9, .3, .6,
        *map(i, (3, -4, 5, 6, -7, 8, 9, 1, 2, -3, 4, 11)), .7]

# (source, entry point, class, parameter sets as the words of the host struct; None: it has no parameters)
KERNELS: list[tuple[str, str, str, list]] = [
    ("e11_gui_plain", "flat_color", "A", [None]),
    ("g01_gui_class_a_rings", "gui_rings", "A", [[.12, .06, *ORANGE, .1, .3, .8, .9], [.3, .02, 1, 1, 1, 1, 0, 0, 0, .5]]),
    ("g02_gui_class_b_checker_hard_edges", "gui_checker", "B", [[8., .5, *ORANGE, .2, .2, .3, 1.], [5., .25, 1, 1, 1, .5, 0, 0, 0, 1]]),
    ("g03_gui_int_arith_bitwise", "gui_int_pattern", "B", [[8., u(m), u(s), i(d)] for m, s, d in ((0, 1, 3), (1, 2, 0), (7, 35, -1), (1, 0, 5))]),
    ("g04_gui_bounded_loop_sdf", "gui_badge_sdf", "A", [[.25, 8., *ORANGE], [.1, 12., .2, .7, 1., 1.]]),
    ("k01_control_flow", "flow", "X", [[t, u(m), i(a)] for t, m, a in ((20., 0, 5), (40., 1, -3), (7.5, 2, 2), (33., 9, 0))]),
    ("k02_aggregates", "deck", "B", [DECK]),
    ("k03_math", "math", "B", [[.35, u(page), *waves(4), *waves(9, .4), *waves(8, 1.1)] for page in range(14)]),
    ("k04_integers", "ints", "X", [[i(a), u(b), u(s), u(page)] for page in range(8) for a, b, s in ((12345, 4000000001, 3), (-2147480000, 17, 37))]),
    ("k05_two_kernels", "plain_rings", "A", [None]),
    ("k05_two_kernels", "tinted_rings", "A", [ORANGE]),
    # Class W: the shader compares constructs with plain ways to say the same, and is white where they agree.
    ("k06_same_meaning", "same_meaning", "W", [[*map(i, (5, -6, 7, 80, 9, 1, 2, -3, 4, 11, 12, 13)), .25, -1.5, 3., 2.]]),
    # Class C: values leave the range, or the output depends on more than 16 fraction bits. They only have to complete.
    ("e10_gui_params", "", "C", [[]]),
    ("g05_gui_class_c_out_of_range_hash", "", "C", [[]]),
    ("r02_gui_params", "", "C", [[]]),
    ("v01_ranges", "", "C", [[]]),
]


def generate(binary: Path, out: Path, sources: list[Path] = SOURCES) -> dict[str, str]:
    """Runs the program over the sources; returns file stem -> text of the kernels and range reports."""
    out.mkdir()
    shutil.copy2(ROOT / "src/rt/q16_rt.npk", out)
    args = []
    for s in sources:
        args += [str(s), f"{s.stem}_refl", str(out / f"{s.stem}_refl.npk"), f"{s.stem}_cpu_fb", str(out / f"{s.stem}_cpu_fb.npk"), str(out / f"{s.stem}.ranges")]
    r = subprocess.run([str(binary), *args], capture_output=True, check=False)
    if r.returncode != 0:
        at = sources[r.returncode - 100] if 100 <= r.returncode < 100 + len(sources) else None
        note = f"; {at.stem}: {(out / f'{at.stem}_cpu_fb.npk').read_text()[:300]}" if at and (out / f"{at.stem}_cpu_fb.npk").is_file() else ""
        raise AssertionError(f"{binary.name} exited {r.returncode}{note}")
    return {p.stem + ("" if p.suffix == ".npk" else p.suffix): p.read_text() for p in sorted(out.iterdir()) if p.stem != "q16_rt"}


# --- Range reports -----------------------------------------------------------


def check_ranges(texts: dict[str, str], sources: list[Path] = SOURCES) -> int:
    total = 0
    for s in sources:
        want = list(RANGES.get(s.stem, []))
        for no, line in enumerate(s.read_text().splitlines(), 1):
            if "//~" in line and not line.startswith("//"):
                want += [(no, note.strip()) for note in line.split("//~", 1)[1].split("|")]
        got = []
        for line in texts[f"{s.stem}.ranges"].splitlines():
            no, message = line.split(" ", 1)
            what, sep, rest = message.partition(", outside the CPU kernel's Q16.16 range of -32768 to 32768")
            assert sep and not rest, message
            got.append((int(no), what.removeprefix("result ")))
        assert sorted(got) == sorted(want), f"{s.stem}: range reports differ\n  extra:   {sorted(set(got) - set(want))}\n  missing: {sorted(set(want) - set(got))}"
        total += len(got)
    return total


# --- The host program --------------------------------------------------------


def entry_points(text: str) -> list[str]:
    return re.findall(r"^pub func:eval_(\w+)_tile_q16 = NIL\($", text, re.M)


def host_program(out: Path, texts: dict[str, str], kernels: list[tuple[str, str, str, list]] = KERNELS) -> Path:
    """host/runner.npk.in with every kernel of `kernels`, numbered in that order."""
    imports, calls = ["use \"./q16_rt.npk\".{EShdKernelSpan};"], []
    for no, (source, entry, _, _) in enumerate(kernels):
        kernel, refl = texts[f"{source}_cpu_fb"], texts[f"{source}_refl"]
        entry = entry or entry_points(kernel)[0]
        imports.append(f'use "./{source}_cpu_fb.npk".{{eval_{entry}_tile_q16}};')
        host = re.search(rf"^pub func:{entry}_params_to_q16 = \w+\((\w+):p\)", refl, re.M)
        params = ""
        if host:
            imports.append(f'use "./{source}_refl.npk".{{{entry}_params_to_q16, {host[1]}}};')
            params = f", raw {entry}_params_to_q16((pb.ptr =>! {host[1]}->)[0i64])"
        calls.append(f"    if (which == {no}i32) {{ relay eval_{entry}_tile_q16(dst, stride, x0, y0, w, h, rw, rh, t{params}); }}\n")
    covered = {(s, e or entry_points(texts[f"{s}_cpu_fb"])[0]) for s, e, _, _ in kernels}
    everything = {(n.removesuffix("_cpu_fb"), e) for n in texts if n.endswith("_cpu_fb") for e in entry_points(texts[n])}
    assert covered == everything, f"kernels no test runs: {sorted(everything - covered)}"

    failsafe = PROG.read_text()
    failsafe = failsafe[failsafe.index("func:failsafe"):]
    failsafe = re.sub(r"        \(EShd.*\n", "", failsafe).replace("        (*) ", "        (EShdKernelSpan)    { exit 6i32; },\n        (*) ")
    program = out / "runner.npk"
    program.write_text((HERE / "host/runner.npk.in").read_text().replace("@IMPORTS@", "\n".join(imports)).replace("@CALLS@", "".join(calls))
                       .replace("@SPANS_KERNEL@", "0").replace("@FAILSAFE@", failsafe))
    return program


def check_text(texts: dict[str, str]) -> None:
    """AT-SHD-24's scan on the generated text: no `+ - * / %` that traps, no unchecked shift, no cast that checks."""
    for name, text in texts.items():
        if not name.endswith("_cpu_fb"):
            continue
        for no, line in enumerate(text.splitlines(), 1):
            code = line.split("//")[0]
            if not code.startswith("    ") or "func:" in code or '"' in code:
                continue
            code = re.sub(r"decreases .*\{", "", code)
            bad = [w for w, rx in (("+", TRAPPING_ADD_RE), ("-", TRAPPING_SUB_RE), ("*", TRAPPING_MUL_RE), ("/", re.compile("/")), ("%", re.compile(r"(?<![-+*])%")),
                                   ("shift", re.compile("<<|>>")), ("wild", re.compile(r"\bwildx?\b"))) if rx.search(code)]
            assert not bad, f"{name}:{no}: {bad} in generated code: {line.strip()}"
        # A block of parameters is read at constant places inside it.
        size = dict(re.findall(r"^    int32\[(\d+)\]:(u) = \[", text, re.M)).keys()
        most = max(map(int, size), default=0)
        assert all(int(k) < most for k in re.findall(r"\bu\[(\d+)i64\]", text)), f"{name}: reads past its parameters"


def check_kernel_ir(ll_path: Path, n_kernels: int = len(KERNELS)) -> int:
    fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(ll_path.read_text(encoding="utf-8"))}
    kernels = {k: v for k, v in fns.items() if "_cpu_fb." in k and ".vt." not in k}
    assert len(kernels) >= 2 * n_kernels, f"found {len(kernels)} kernel functions in the IR"
    check_functions(kernels, "kernel")
    for name, body in kernels.items():
        # What is left of Nitpick's checks: constant places in the parameter block, and counters that run down.
        codes = set(re.findall(r"@npk_trap\(i32 (-?\d+)", body))
        assert codes <= {"-4099", "-4119"}, f"{name} can trap with {codes}"
        assert "with.overflow" not in body, f"{name} has checked arithmetic"
    return len(kernels)


def check_functions(fns: dict[str, str], what: str) -> None:
    for kind, pattern in (("floating-point op", FLOAT_RE), ("indirect call", INDIRECT_RE)):
        found = [f"{nm}: {ln.strip()}" for nm, body in fns.items() for ln in body.splitlines() if pattern.search(ln.split('c"')[0])]
        assert not found, f"{kind} in the {what}'s IR:\n  " + "\n  ".join(found[:10])
    graph = {nm: {a or b for a, b in NAME_RE.findall(body)} & fns.keys() for nm, body in fns.items()}
    for root in graph:
        seen: set[str] = set()
        todo = list(graph[root])
        while todo:
            cur = todo.pop()
            assert cur != root, f"recursion in the {what}'s IR involving {root}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])


def words(values: list | None) -> bytes:
    return b"".join(struct.pack("<" + (v[0] if isinstance(v, tuple) else "f"), v[1] if isinstance(v, tuple) else v) for v in values or [])


# (image name, number of the kernel, width, height, time_s, words of the parameters)
Job = tuple[str, int, int, int, float, bytes]


def all_jobs(texts: dict[str, str]) -> list[Job]:
    """Every kernel with every parameter set, and once each on targets smaller than a group of pixels."""
    jobs: list[Job] = []
    for no, (source, entry, cls, sets) in enumerate(KERNELS):
        for k, values in enumerate(sets):
            data = words(values)
            if cls == "C":
                size = max(map(int, re.findall(r"^pub fixed int64:\w+_BYTES = (\d+)i64;$", texts[f"{source}_refl"], re.M)))
                data = words([.25 + n * .125 for n in range(size // 4)])
            sizes = [(WIDTH, HEIGHT, t) for t in ((0.0,) if cls == "X" else (0.0, 1.015625))]
            for w, h, t in sizes + ([(3, 2, 0.5), (4, 1, 0.5)] if k == 0 else []):
                name = f"{entry or source}.{k}.{t:g}" + ("" if (w, h) == (WIDTH, HEIGHT) else f".{w}x{h}")
                jobs.append((name, no, w, h, t, data))
    return jobs


def render(program: Path, out: Path, jobs: list[Job]) -> dict[str, bytes]:
    """Runs the host program over the jobs; image name -> BGRA8 pixels. It checks tiles and untouched bytes itself."""
    out.mkdir()
    r = subprocess.run([str(program), "spans"], check=False)
    assert r.returncode == 0, f"{program.name}: tile bounds check exited {r.returncode} (see check_spans in runner.npk.in)"

    def batch(part: list[Job]) -> None:
        args = []
        for name, no, w, h, t, data in part:
            (out / f"{name}.params").write_bytes(data or b"\0" * 4)
            args += [str(no), str(w), str(h), str(int(t * 65536)), str(out / f"{name}.params"), str(out / f"{name}.bgra")]
        r = subprocess.run([str(program), *args], check=False)
        assert r.returncode == 0, f"{program.name} exited {r.returncode} (20: wrote outside a tile, 30..35: tiles differ from the whole) on one of {[job[0] for job in part]}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(batch, [part for part in (jobs[k::8] for k in range(8)) if part]))
    return {job[0]: (out / f"{job[0]}.bgra").read_bytes() for job in jobs}


# --- Pixels ------------------------------------------------------------------


def compare(name: str, cls: str, gpu: bytes, cpu_bgra: bytes, width: int = WIDTH, height: int = HEIGHT) -> None:
    cpu = bytearray(cpu_bgra)
    cpu[0::4], cpu[2::4] = cpu_bgra[2::4], cpu_bgra[0::4]
    assert len(gpu) == len(cpu) == width * height * 4, name
    diff = [abs(a - b) for a, b in zip(gpu, cpu)]
    far = [k for k in range(0, len(diff), 4) if max(diff[k:k + 4]) > 3]
    square = sum(d * d for d in diff) / len(diff)
    psnr = 10 * math.log10(255 ** 2 / square) if square else 99.0

    def on_edge(k: int) -> bool:
        x, y = (k // 4) % width, (k // 4) // width
        near = [gpu[(yy * width + xx) * 4:(yy * width + xx) * 4 + 4] for yy in range(max(0, y - 1), min(height, y + 2)) for xx in range(max(0, x - 1), min(width, x + 2))]
        return any(max(p[c] for p in near) - min(p[c] for p in near) > 32 for c in range(4))

    if cls == "A":
        fine = not far and psnr >= 46.0
    elif cls == "B":
        fine = len(far) <= 0.02 * width * height and all(map(on_edge, far))
    else:
        fine = max(diff) <= 1
    if not fine:
        k = (far or [max(range(len(diff)), key=diff.__getitem__) // 4 * 4])[0]
        raise AssertionError(f"{name}: class {cls} image differs from lavapipe's: {len(far)} pixels by more than 3, PSNR {psnr:.1f} dB; "
                             f"at ({(k // 4) % width}, {(k // 4) // width}) GPU {tuple(gpu[k:k + 4])}, CPU {tuple(cpu[k:k + 4])}")


def check_images(images: dict[str, bytes]) -> int:
    with zipfile.ZipFile(IMAGES) as z:
        gpu = {n.removesuffix(".rgba"): z.read(n) for n in z.namelist()}
    for name, image in images.items():
        if name.startswith("same_meaning."):
            assert set(image) == {255}, f"{name}: a construct of k06_same_meaning does not mean what the plain form beside it means"
    cls = {e: c for _, e, c, _ in KERNELS if c not in "CW"}
    mine = {n: v for n, v in images.items() if n.split(".")[0] in cls and "x" not in n.rsplit(".", 1)[-1]}
    assert set(mine) == set(gpu), f"images to add to or remove from {IMAGES.name}: {sorted(set(mine) ^ set(gpu))}"
    for name in sorted(gpu):
        compare(name, cls[name.split(".")[0]], gpu[name], mine[name])
    return len(gpu)


# --- The generator -----------------------------------------------------------


def check_generator_ir(ll_path: Path) -> int:
    fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(ll_path.read_text(encoding="utf-8"))}
    fns = {k: v for k, v in fns.items() if k.split(".")[1:2] and k.split(".")[1] in MODULES and ".vt." not in k}
    for m in MODULES:
        assert any(k.startswith(f"npk.{m}.") for k in fns), f"no function of {m} in the IR"
    assert len(fns) >= 120, f"expected >= 120 generator functions in the IR, found {len(fns)}"
    check_functions(fns, "generator")
    return len(fns)


def check_nikos(ll_path: Path) -> str:
    def run(*entry: str) -> str:
        r = subprocess.run([str(ROOT / "scripts/verify_nikos.sh"), str(ll_path), *entry], text=True, capture_output=True, check=False)
        assert r.returncode == 0, f"verify_nikos.sh failed:\n{r.stdout}\n{r.stderr}"
        return r.stdout

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(lambda e: run(*e), [(), ("npk.wp15_cpu_kernel.nikos_symbolic_range_harness",)]))
    if "SKIPPED" in outs[0]:
        return "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
    for out in outs:
        assert "The program is SAFE on this entry point" in out and "0 errors, 0 unproven" in out, out
    line = next(ln for ln in outs[1].splitlines() if "The program is SAFE" in ln)
    return f"concrete + symbolic {line.split(':', 1)[1].strip()}"


def check_goldens(texts: dict[str, str]) -> None:
    have = {p.stem: p.read_text() for p in GOLDEN.glob("*.npk")}
    assert set(have) == set(GOLDENS), f"goldens to add or remove: {sorted(set(have) ^ set(GOLDENS))}"
    changed = [n for n in GOLDENS if have[n] != texts[n]]
    assert not changed, f"generated text differs from the goldens (see this file's header): {changed}"


# (name, file, target, replacement)
KERNEL, RANGE = "emit_cpu_simd_fb.npk", "cpu_range.npk"
FAULTS = [
    ("store_in_every_lane", KERNEL, "    if (m < 0i32) {\n        drop say_comp(w, value);", "    if (m < 1000000i32) {\n        drop say_comp(w, value);"),
    ("early_exits_forgotten", KERNEL, "if ((t < i) || (t > end_pos)) { closed = false; }", "if (t < i) { closed = false; }"),
    ("matrix_transposed", KERNEL, "cols, l, k % rows, rows, r,", "cols, l, (k % rows) *% cols, 1i64, r,"),
    ("tile_row_from_zero", KERNEL, "raw q16_pixel_centre(y0 +% row, rect_h)", "raw q16_pixel_centre(row, rect_h)"),
    ("unsigned_shift_as_signed", KERNEL, 'is (u) : "u32_shr_x4" : "i32_shr_x4"', 'is (u) : "i32_shr_x4" : "i32_shr_x4"'),
    ("switch_default_always", KERNEL, "drop flow_edge(w, b, def, true, some, true);", "drop flow_edge(w, b, def, false, some, true);"),
    ("loop_runs_once", RANGE, "if ((r.arrives[lp.header] >= 0i64) && (lp.left > 0i64)) {", "if ((r.arrives[lp.header] >= 0i64) && (lp.left < 0i64)) {"),
    ("last_arm_wins", RANGE, "Span64:v = raw join(r.saved[at +% k], r.cells[from +% k]);", "Span64:v = r.cells[from +% k];"),
    ("zero_divisor_forgotten", RANGE, "bool:up = (a.hi > 0i64) || (", "bool:up = ((a.hi > 0i64) && (b.hi > 0i64)) || ("),
    ("range_note_ignored", RANGE, "if (m.has_range) {", "if (m.has_range && (bt.scalar != ScalarKind.F32)) {"),
]


def caught(item: tuple[str, str, str, str], work: Path) -> str:
    name, file, target, repl = item
    source = (BACKENDS / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp15_cpu_kernel").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp15_cpu_kernel")
    (copy / "src/backends" / file).write_text(source.replace(target, repl), encoding="utf-8")
    exe = build_o0(copy / "tests/wp15_cpu_kernel/wp15_cpu_kernel.npk", copy / "bin")
    try:
        texts = generate(exe, copy / "out")
        check_ranges(texts)
        check_text(texts)
        program = build_o0(host_program(copy / "out", texts), copy / "runner")
        check_images(render(program, copy / "images", all_jobs(texts)))
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def build(program: Path, out: Path) -> str:
    r = subprocess.run([str(ROOT / "scripts/build.sh"), "-o", str(out), str(program)], text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stderr
    assert "NITPICK" not in r.stderr, r.stderr
    return r.stdout.strip()


def check_generator(work: Path) -> tuple[dict[str, str], str]:
    """The program as scripts/build.sh builds it, with proof obligations: unit tests and text at both optimization levels."""
    prefix = build(PROG, work / "bin")
    texts = generate(Path(f"{prefix}.O0"), work / "o0")
    assert generate(Path(f"{prefix}.O2"), work / "o2") == texts, "-O0 and -O2 write different text"
    return texts, Path(f"{prefix}.ll").read_text(encoding="utf-8")


def check_kernels(work: Path, quick: Path) -> tuple[dict[str, str], int, int, int, int]:
    """Everything about the generated text."""
    texts = generate(quick, work / "kernels")
    n_reports = check_ranges(texts)
    check_text(texts)
    runner = build(host_program(work / "kernels", texts), work / "runner")
    n_fns = check_kernel_ir(Path(f"{runner}.ll"))
    images = render(Path(f"{runner}.O0"), work / "images_o0", all_jobs(texts))
    assert render(Path(f"{runner}.O2"), work / "images_o2", all_jobs(texts)) == images, "kernels draw different pixels at -O0 and -O2"
    return texts, n_reports, n_fns, len(images), check_images(images)


def main() -> None:
    update = sys.argv[1:] == ["--update-golden"]
    assert update or not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp15-") as tmp, ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        work = Path(tmp)
        generator = pool.submit(check_generator, work)
        # The same program without proof obligations is ready much sooner, and its IR is the same.
        quick = build_o0(PROG, work / "quick")
        ll = quick.with_name(f"{PROG.stem}.ll")
        quick.with_name("m.ll").rename(ll)
        n_fns = check_generator_ir(ll)
        nikos = pool.submit(check_nikos, without_unused_runtime(ll, work / "nikos"))
        kernels = pool.submit(check_kernels, work, quick)
        faults = [] if update else [pool.submit(caught, f, work) for f in FAULTS]
        texts, n_reports, n_kernel_fns, n_images, compared = kernels.result()
        if update:
            GOLDEN.mkdir(parents=True, exist_ok=True)
            for n in GOLDENS:
                (GOLDEN / f"{n}.npk").write_text(texts[n])
        check_goldens(texts)
        built_texts, built_ll = generator.result()
        assert built_ll == ll.read_text(encoding="utf-8") and built_texts == texts, "scripts/build.sh and the quick build differ"
        nikos_note = nikos.result()
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP15_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-15 PASS (PORT-SHD-10, AT-SHD-17 Tier 0): {len(KERNELS)} CPU kernels of {len(SOURCES)} shaders compile unedited with no-wildx, "
        f"{n_kernel_fns} IR funcs with 0 floats/indirect/recursion/checked arithmetic, {n_images} images equal at -O0 and -O2 and in tiles of any shape, "
        f"{compared} within the class A/B limits of lavapipe, 24 tile spans checked, {n_reports} range reports as noted, {len(GOLDENS)} goldens equal, "
        f"{n_fns} generator IR funcs with 0 floats/indirect/recursion, {len(messages)}/{len(FAULTS)} planted faults caught, {nikos_note}"
    )


if __name__ == "__main__":
    main()
