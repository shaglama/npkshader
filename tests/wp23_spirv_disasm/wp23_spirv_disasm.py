#!/usr/bin/env python3
"""WP-SHD-23 (AT-SHD-12): verifies src/backends/spirv_disasm_debug.npk and the emitter's debug information.

  - Every shader of the corpus, of src/api_cli/stdlib_ui and of the feature cases of WP-SHD-11 is compiled with and
    without debug information. Without its debug instructions the one module is the other, word for word but for the
    id bound; every block says which line it comes from; and it is valid where spirv-val is installed.
  - The text of every corpus module equals tests/golden/spirv_text/NAME.txt, and for three shaders with debug
    information NAME.source.txt. After a deliberate change:
        python3 tests/wp23_spirv_disasm/wp23_spirv_disasm.py --update-golden
    and say in the commit why the text changed.
  - Where spirv-dis is installed (on PATH, or named by SPIRV_DIS) it prints the same text, letter for letter, for all
    of these modules in both styles.
  - 200,000 numbers are written as C writes them with `%.9g`.
  - The instructions given for a source line are those the module says come from it.
  - A program of two files, one with more text than an instruction can hold, keeps both and says which each line is in.
  - Damaged modules never trap; hand-made ones test names that clash, long names and text that stops.
  - No float, indirect call or recursion in the IR; NIKOS proves both harnesses; six planted faults are caught
    without spirv-dis and spirv-val."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "tests/wp23_spirv_disasm/wp23_spirv_disasm.npk"
SOURCES = [*emitter.CORPUS, *sorted(emitter.CASES.glob("*.npksl"))]
GOLDEN = ROOT / "tests/golden/spirv_text"
WITH_SOURCE = ("c06_particle_step_max_trips", "f02_textured_sampled", "g01_gui_class_a_rings")
STYLES = {"raw": ["--raw-id"], "names": []}

SOURCE_CONTINUED, SOURCE, NAME, MEMBER_NAME, STRING, LINE = 2, 3, 5, 6, 7, 8
LABEL, FUNCTION, FUNCTION_END, SELECTION_MERGE, LOOP_MERGE = 248, 54, 56, 247, 246


def run(binary: Path, *args: object) -> int:
    return subprocess.run([str(binary), *map(str, args)], check=False).returncode


def words(data: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(data) // 4}I", data)


def instructions(module: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    out, pc = [], 5
    while pc < len(module):
        count = module[pc] >> 16
        out.append((module[pc] & 0xFFFF, module[pc + 1:pc + count]))
        pc += count
    return out


# --- Modules -----------------------------------------------------------------


LIB = """struct Mask { lo: f32, hi: f32, };
fn mask_of(m: Mask, x: f32) -> f32 {
  return smoothstep(m.lo, m.hi, x);
}
"""
# A name for every kind of thing that has one, two source files, and more text than one instruction can hold, with a
# character of several bytes wherever it is cut.
TWO_FILES = """import lib::{Mask, mask_of};
struct Params { mask: Mask, tint: vec4<f32>, };
fn shade(uv: vec2<f32>, p: Params) -> vec4<f32> {
  var level = mask_of(p.mask, uv.x);
  if level > 0.5 { level *= 0.5; }
  return p.tint * level;
}
@gui_fragment
fn two_files(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: Params) -> vec4<f32> {
  return shade(in_uv * rect_px, params);
}
""" + "// " + "é€𝄞" * 40_000 + "\n" + "// end\n" * 9_000


def compile_all(binary: Path, out: Path) -> dict[str, tuple[bytes, bytes]]:
    """Name -> the module without and with debug information."""
    out.mkdir()
    (out / "lib.npksl").write_text(LIB)
    args = [out / "lib.npksl"]
    for s in SOURCES:
        args += [s, s.name, out / f"{s.stem}.spv", out / f"{s.stem}.debug.spv"]
    code = run(binary, "emit", *args)
    assert code == 0, f"{binary.name} emit exited {code}"
    return {s.stem: ((out / f"{s.stem}.spv").read_bytes(), (out / f"{s.stem}.debug.spv").read_bytes()) for s in SOURCES}


def check_two_files(binary: Path, out: Path) -> None:
    (out / "two.npksl").write_text(TWO_FILES)
    assert run(binary, "emit", out / "lib.npksl", out / "two.npksl", "main", out / "two.spv", out / "two.debug.spv") == 0
    a, b = words((out / "two.spv").read_bytes()), words((out / "two.debug.spv").read_bytes())
    code = instructions(b)
    assert [i for i in code if i[0] not in (SOURCE_CONTINUED, SOURCE, NAME, MEMBER_NAME, STRING, LINE)] == instructions(a)

    def chars(args: tuple[int, ...]) -> str:
        return struct.pack(f"<{len(args)}I", *args).rstrip(b"\0").decode()     # fails if a character is cut in two

    files = {args[0]: chars(args[1:]) for op, args in code if op == STRING}
    assert sorted(files) == [a[3], a[3] + 1] and sorted(files.values()) == ["lib", "main"], files
    source: dict[str, list[str]] = {}
    for op, args in code:
        if op == SOURCE:
            current = source.setdefault(files[args[2]], [])
            current.append(chars(args[3:]))
        elif op == SOURCE_CONTINUED:
            current.append(chars(args))
    assert {f: "".join(parts) for f, parts in source.items()} == {"lib": LIB, "main": TWO_FILES} and len(source["main"]) == 2, "source text differs"
    lines = {(files[args[0]], args[1]) for op, args in code if op == LINE}
    assert lines == {("lib", 3), *(("main", n) for n in (4, 5, 6, 9, 10))}, sorted(lines)
    names = {chars(args[1:]) for op, args in code if op == NAME} | {chars(args[2:]) for op, args in code if op == MEMBER_NAME}
    assert names >= {"mask_of", "Mask", "lo", "hi", "m", "x", "shade", "Params", "mask", "tint", "uv", "p", "level", "two_files", "in_uv", "result",
                     "GuiPush", "rect_px", "time_s", "gui_push"}, sorted(names)
    text = texts(binary, "source", [out / "two.debug.spv"], out)[out / "two.debug.spv"]
    assert "; lib:3: return smoothstep(m.lo, m.hi, x);\n" in text and "; main:5: if level > 0.5 { level *= 0.5; }\n" in text
    assert "é" not in text and "OpLine" not in text


def check_debug(name: str, release: bytes, debug: bytes, source: str) -> None:
    a, b = words(release), words(debug)
    ia, ib = instructions(a), instructions(b)
    left = [i for i in ib if i[0] not in (SOURCE_CONTINUED, SOURCE, NAME, MEMBER_NAME, STRING, LINE)]
    assert left == ia, f"{name}: debug information changes other instructions"
    assert not [op for op, _ in ia if op in (SOURCE_CONTINUED, SOURCE, NAME, MEMBER_NAME, STRING, LINE)], f"{name}: debug instructions in a release module"
    strings = [args for op, args in ib if op == STRING]
    assert [s[0] for s in strings] == [a[3]] and b[3] == a[3] + 1, f"{name}: the id of the file name is not the last one"

    text = b"".join(struct.pack(f"<{len(args)}I", *args)[12 if op == SOURCE else 0:].rstrip(b"\0") for op, args in ib if op in (SOURCE, SOURCE_CONTINUED))
    assert text.decode() == source, f"{name}: the source text in the module is not the source"
    count = source.count("\n") + 1
    line, seen = 0, set()
    for k, (op, args) in enumerate(ib):
        if op in (LABEL, FUNCTION):
            line = 0
        elif op == LINE:
            assert args[0] == a[3] and 1 <= args[1] <= count and args[2] >= 1, f"{name}: OpLine {args}"
            assert ib[k - 1][0] not in (LINE, SELECTION_MERGE, LOOP_MERGE), f"{name}: OpLine after {ib[k - 1][0]}"
            line = args[1]
            seen.add(line)
        elif op == FUNCTION_END:
            pass
        elif op > 200 and op not in (SELECTION_MERGE, LOOP_MERGE, 331) and op != 255:
            assert line, f"{name}: instruction {k} (opcode {op}) has no line"
    # Lines that must have become something: those that return a value or store to memory.
    for n, row in enumerate(source.split("\n"), 1):
        if re.match(r"\s*return [^;]*\w\(", row):
            assert n in seen, f"{name}:{n}: no instruction comes from: {row.strip()}"


def check_valid(directory: Path) -> str:
    tool = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val")
    if not tool:
        return "spirv-val SKIPPED (not installed)"
    files = sorted(directory.glob("*.debug.spv"))
    loop = 'v="$1"; shift; for m; do o=$("$v" --target-env vulkan1.3 --scalar-block-layout "$m" 2>&1) || { echo "$m: $o"; exit 1; }; done'
    r = subprocess.run(["sh", "-c", loop, "sh", tool, *map(str, files)], text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stdout
    return f"{len(files)} debug modules valid under spirv-val"


# --- Text --------------------------------------------------------------------


def texts(binary: Path, style: str, files: list[Path], out: Path) -> dict[Path, str]:
    out.mkdir(exist_ok=True)
    pairs = [(f, out / f"{f.parent.name}.{f.stem}.{style}.txt") for f in files]
    code = run(binary, "text", style, *(x for p in pairs for x in p))
    assert code == 0, f"text {style} exited {code}"
    return {f: t.read_text() for f, t in pairs}


def check_against_spirv_dis(got: dict[str, dict[Path, str]]) -> str:
    tool = os.environ.get("SPIRV_DIS") or shutil.which("spirv-dis")
    if not tool:
        return "spirv-dis SKIPPED (not installed)"

    def one(job: tuple[str, Path]) -> None:
        style, f = job
        want = subprocess.run([tool, "--no-color", *STYLES[style], str(f)], text=True, capture_output=True, check=True).stdout
        if want != got[style][f]:
            row, a, b = next(((n, a, b) for n, (a, b) in enumerate(zip(want.split("\n"), got[style][f].split("\n")), 1) if a != b), (0, "", ""))
            raise AssertionError(f"{f.name} ({style}), line {row}: spirv-dis has {a!r}, not {b!r}")

    jobs = [(style, f) for style in STYLES for f in got[style]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, jobs))
    return f"{len(jobs)} texts equal spirv-dis"


def golden_texts(binary: Path, modules: Path, out: Path) -> dict[str, str]:
    names = texts(binary, "names", sorted(emitter.GOLDEN.glob("*.spv")), out)
    want = {f"{f.stem}.txt": t for f, t in names.items()}
    source = texts(binary, "source", [modules / f"{n}.debug.spv" for n in WITH_SOURCE], out)
    return want | {f"{f.name.split('.')[0]}.source.txt": t for f, t in source.items()}


def check_goldens(want: dict[str, str]) -> int:
    have = {p.name: p.read_text() for p in GOLDEN.glob("*.txt")}
    assert set(have) == set(want), f"goldens to add or remove: {sorted(set(have) ^ set(want))}"
    changed = [n for n in want if want[n] != have[n]]
    assert not changed, f"disassembly differs from the goldens (see this file's header): {changed}"
    return len(want)


def check_lines(binary: Path, modules: Path, names: dict[Path, str], out: Path) -> int:
    """Asks for every line of three shaders, and compares with what the whole text says."""
    args, want = [], []
    for name in WITH_SOURCE:
        f = modules / f"{name}.debug.spv"
        by_line: dict[int, list[str]] = {}
        line = 0
        for row in names[f].split("\n"):
            m = re.match(r"\s+OpLine %\w+ (\d+) \d+$", row)
            if m:
                line = int(m[1])
            elif re.search(r"= OpLabel$|= OpFunction |^\s+OpFunctionEnd$", row):
                line = 0
            elif line:
                by_line.setdefault(line, []).append(row)
        for n in range(1, (emitter.ROOT / "tests/corpus" / f"{name}.npksl").read_text().count("\n") + 2):
            want.append((name, n, "".join(r + "\n" for r in by_line.get(n, []))))
            args += [f, f"{name}.npksl", n, out / f"{name}.{n}.line"]
        args += [f, "other.npksl", 20, out / f"{name}.0.line"]
        want.append((name, 0, ""))
    assert run(binary, "line", *args) == 0
    for name, n, text in want:
        got = (out / f"{name}.{n}.line").read_text()
        assert got == text, f"{name}:{n}:\n{got}\nexpected:\n{text}"
    assert sum(bool(t) for _, _, t in want) > 30
    return len(want)


def f32_text(bits: int) -> str:
    v = struct.unpack("<f", struct.pack("<I", bits))[0]
    e, frac = bits >> 23 & 255, bits & 0x7FFFFF
    if e == 255:
        digits = f"{frac << 1:06x}".rstrip("0")
        return ("-" if bits >> 31 else "") + "0x1" + ("." + digits if digits else "") + "p+128"
    if e == 0 and frac:
        mantissa, power = re.fullmatch(r"(-?0x1(?:\.[0-9a-f]*)?)p(-\d+)", v.hex()).groups()
        return (mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa) + "p" + power
    return "%.9g" % v


def check_floats(binary: Path, out: Path) -> int:
    rng = random.Random(23)
    bits = [rng.getrandbits(32) for _ in range(100_000)]
    bits += [struct.unpack("<I", struct.pack("<f", rng.choice((-1, 1)) * rng.randrange(10**9) / 10 ** rng.randrange(13)))[0] for _ in range(98_000)]
    bits += [(e << 23) + d & 0xFFFFFFFF for e in range(512) for d in (-1, 0, 1)] + [rng.getrandbits(23) for _ in range(500)]
    (out / "floats.bin").write_bytes(struct.pack(f"<{len(bits)}I", *bits))
    assert run(binary, "floats", out / "floats.bin", out / "floats.txt") == 0
    got = (out / "floats.txt").read_text().split("\n")
    wrong = [(hex(b), f32_text(b), t) for b, t in zip(bits, got) if f32_text(b) != t]
    assert len(got) == len(bits) + 1 and not wrong, f"{len(wrong)} floats are written wrongly, the first (bits, expected, got): {wrong[0]}"
    return len(bits)


def string(s: bytes) -> list[int]:
    s += b"\0" * (4 - len(s) % 4)
    return list(struct.unpack(f"<{len(s) // 4}I", s))


def module(*code: list[int], bound: int = 20) -> bytes:
    flat = [0x07230203, 0x00010600, 0, bound, 0, *(w for i in code for w in ([len(i) << 16 | i[0], *i[1:]]))]
    return struct.pack(f"<{len(flat)}I", *flat)


HEAD = "; SPIR-V\n; Version: 1.6\n; Generator: Khronos; 0\n; Bound: 20\n; Schema: 0\n"
P = " " * 15


def hand_made() -> list[tuple[str, bytes, int, str]]:
    """(what, module, exit code, text in the style `names`): exit code 3 means that the text stops."""
    void = [19, 3]
    return [
        ("nothing", b"", 3, ""),
        ("no SPIR-V", b"\x89PNG\r\n\x1a\n" * 8, 3, ""),
        ("header only", module(), 0, HEAD),
        ("names that clash, are empty or no names",
         module([NAME, 3, *string(b"a b")], [NAME, 4, *string(b"a_b")], [NAME, 5, *string(b"")], [NAME, 6, *string(b"a.b")], [NAME, 7, *string(b"a_b_0")],
                [NAME, 3, *string(b"late")], [19, 3], [20, 4], [26, 5], [21, 6, 32, 1], [22, 7, 32]),
         0, HEAD + f'{P}OpName %a_b "a b"\n{P}OpName %a_b_0 "a_b"\n{P}OpName %_ ""\n{P}OpName %a_b_1 "a.b"\n{P}OpName %a_b_0_0 "a_b_0"\n{P}OpName %a_b "late"\n'
         "        %a_b = OpTypeVoid\n      %a_b_0 = OpTypeBool\n          %_ = OpTypeSampler\n      %a_b_1 = OpTypeInt 32 1\n    %a_b_0_0 = OpTypeFloat 32\n"),
        ("quotes", module([STRING, 3, *string(b'a "b" \\ c')]), 0, HEAD + '          %3 = OpString "a \\"b\\" \\\\ c"\n'),
        ("an opcode the compiler does not write", module([1, 3, 4], void), 0, HEAD + f"{P}OpUnknown(1) 3 4\n       %void = OpTypeVoid\n"),
        ("numbers of a type", module([21, 3, 32, 1], [21, 4, 32, 0], [43, 3, 5, 0xFFFFFFFE], [43, 4, 6, 0xFFFFFFFE], [22, 7, 32], [43, 7, 8, 0xBF800000]),
         0, HEAD + "        %int = OpTypeInt 32 1\n       %uint = OpTypeInt 32 0\n     %int_n2 = OpConstant %int -2\n"
         "%uint_4294967294 = OpConstant %uint 4294967294\n      %float = OpTypeFloat 32\n   %float_n1 = OpConstant %float -1\n"),
        ("too short an instruction", module(void, [21, 4, 32]), 3, HEAD + "       %void = OpTypeVoid\n; not SPIR-V from word 7\n"),
        ("past the end", module(void)[:-4], 3, HEAD + "; not SPIR-V from word 5\n"),
        ("an instruction of no words", module(void) + b"\0" * 8, 3, HEAD + "       %void = OpTypeVoid\n; not SPIR-V from word 7\n"),
        ("an id above the bound", module(void, [20, 20]), 3, HEAD + "       %void = OpTypeVoid\n; not SPIR-V from word 7\n"),
        ("a string without an end", module([STRING, 3, 0x61616161]), 3, HEAD + "; not SPIR-V from word 5\n"),
        ("something after a string", module([STRING, 3, 0x61, 5]), 3, HEAD + "; not SPIR-V from word 5\n"),
        ("a name of 300 letters", module([NAME, 3, *string(b"x" * 300)], void), 0, HEAD + f'{P}OpName %{"x" * 255} "{"x" * 300}"\n%{"x" * 255} = OpTypeVoid\n'),
    ]


def check_hand_made(binary: Path, out: Path) -> int:
    cases = hand_made()
    for k, (what, data, code, text) in enumerate(cases):
        f = out / f"hand{k}.spv"
        f.write_bytes(data)
        got_code = run(binary, "text", "names", f, out / f"hand{k}.txt")
        assert got_code in (0, 3), f"{what}: the program trapped (exit {got_code})"
        got = (out / f"hand{k}.txt").read_text()
        assert (got_code, got) == (code, text), f"{what}: exit {got_code}\n{got}\nexpected exit {code}\n{text}"
    # Names of names of names: each type is an array of the last one with a length of that type. Without a limit
    # the text would double at every step.
    towers = module(*([28, k + 1, k, k] for k in range(1, 5000)), bound=5001)
    (out / "tower.spv").write_bytes(towers)
    assert run(binary, "text", "names", out / "tower.spv", out / "tower.txt") == 0
    assert (out / "tower.txt").stat().st_size < 5_000_000
    return len(cases) + 1


# --- Planted faults ----------------------------------------------------------

# (name, file, target, replacement)
FAULTS = [
    ("tie_rounds_up", "f32_text.npk", "((half == 0i32) && ((q % 2i64) == 1i64))", "(half == 0i32)"),
    ("line_holds_over_labels", "emit_spirv_1_6.npk", "        em.last_line = NO_SPAN;\n        pass NIL;", "        pass NIL;"),
    ("names_take_ids", "emit_spirv_1_6.npk", "    if (em.file_count == 0i64) { pass NIL; }\n    List<uint32>:ops",
     "    if (em.file_count == 0i64) { pass NIL; }\n    em.next_id = em.next_id +% 1i64;\n    List<uint32>:ops"),
    ("name_used_twice", "spirv_disasm_debug.npk", "if (taken < 0i64) {", "if (true) {"),
    ("word_count_trusted", "spirv_disasm_debug.npk", "if ((wc < 1i64) || (wc > (n -% pc))) { pass rd; }", "if (wc < 1i64) { pass rd; }"),
    ("wrong_opcode_name", "spirv_disasm_debug.npk", "177 SLessThan ", "177 ULessThan "),
]


def check_all(binary: Path, work: Path) -> tuple[Path, dict[str, dict[Path, str]]]:
    """Everything that needs no other tool. Returns the folder of the modules and the texts of all of them."""
    modules = work / "modules"
    for s, (release, debug) in zip(SOURCES, compile_all(binary, modules).values()):
        check_debug(s.stem, release, debug, s.read_text())
    out = work / "out"
    out.mkdir()
    files = [*sorted(modules.glob("*.spv")), *sorted(emitter.GOLDEN.glob("*.spv"))]
    got = {style: texts(binary, style, files, out) for style in STYLES}
    check_goldens(golden_texts(binary, modules, out))
    check_lines(binary, modules, got["names"], out)
    check_floats(binary, out)
    check_hand_made(binary, out)
    check_two_files(binary, modules)
    code = run(binary, "broken", 11, 40, *files)
    assert code == 0, f"reading damaged modules exited {code}"
    return modules, got


def caught(item: tuple[str, str, str, str], work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src/backends" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp23_spirv_disasm").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp23_spirv_disasm")
    (copy / "src/backends" / file).write_text(source.replace(target, repl), encoding="utf-8")
    binary = emitter.build_o0(copy / "tests/wp23_spirv_disasm" / PROG.name, copy / "bin")
    try:
        check_all(binary, copy)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    update = sys.argv[1:] == ["--update-golden"]
    assert update or not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp23-") as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        work = Path(tmp)
        faults = [] if update else [pool.submit(caught, f, work) for f in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        o0, o2 = Path(f"{prefix}.O0"), Path(f"{prefix}.O2")
        assert run(o0) == 0 and run(o2) == 0
        if update:
            GOLDEN.mkdir(parents=True, exist_ok=True)
            compile_all(o2, work / "modules")
            want = golden_texts(o2, work / "modules", work / "golden")
            for p in GOLDEN.glob("*.txt"):
                if p.name not in want:
                    p.unlink()
            for name, text in want.items():
                (GOLDEN / name).write_text(text)
            print(f"{len(want)} texts written to {GOLDEN.relative_to(ROOT)}")
            return
        nikos = pool.submit(emitter.check_nikos, Path(f"{prefix}.ll"), "npk.wp23_spirv_disasm.nikos_symbolic_disasm_harness")
        for level in ("o0", "o2"):
            (work / level).mkdir()
        slow = pool.submit(check_all, o0, work / "o0")
        modules, got = check_all(o2, work / "o2")
        slow_modules, slow_got = slow.result()
        same = all((slow_modules / p.name).read_bytes() == p.read_bytes() for p in modules.glob("*.spv"))
        assert same and all([*slow_got[s].values()] == [*got[s].values()] for s in STYLES), "-O0 and -O2 write different modules or texts"
        dis_note, val_note = check_against_spirv_dis(got), check_valid(modules)
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("spirv_disasm_debug", "f32_text", "spirv_ops", "text_out"), 40)
        nikos_note = nikos.result()
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP23_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-23 PASS (AT-SHD-12): {len(got['names'])} modules as text, {len(list(GOLDEN.glob('*.txt')))} goldens equal, {dis_note}, {val_note}, "
        f"{len(SOURCES)} modules without debug information are the ones with it stripped, floats as %.9g, {len(hand_made()) + 1} hand-made modules, "
        f"damaged modules never trap, {n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(messages)}/{len(FAULTS)} planted faults caught, {nikos_note}"
    )


if __name__ == "__main__":
    main()
