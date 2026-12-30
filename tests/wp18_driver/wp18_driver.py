#!/usr/bin/env python3
"""WP-SHD-18 (PORT-SHD-11, AT-SHD-19): verifies src/api_cli/{compiler_driver,npkshd_format}.npk.

  - The program's unit tests: XXH64 against published values, what a bundle holds for a module with several kinds of entry
    point, what is left out when it is not asked for.
  - Every shader of the corpus, of src/api_cli/stdlib_ui, of the feature cases of WP-SHD-11 and WP-SHD-15 and the 48 random
    ones of WP-SHD-17 compile to every target, under both block layouts and with debug information. The bundles are read
    here by a second reader with a second XXH64: header, checksum, sections, entry points and bindings are right, and
    their contents are the files the same run wrote. The loader finds the same.
  - The bundles hash to tests/golden/bundles.txt. After a deliberate change to what the compiler writes:
        python3 tests/wp18_driver/wp18_driver.py --update-golden
    and say in the commit why it changed.
  - The `*_spv.npk` modules compile with no-wildx, and a program that adds up their words gets the sum of the `.spv` files.
  - Folded and pruned SPIR-V follows the emitter's rules and is valid where spirv-val is installed.
  - AT-SHD-19: a bundle with any bit flipped, cut at any length, or with a section table that makes no sense is refused,
    and what the loader does accept is, byte for byte, what the writer would write.
  - -O0 and -O2 agree; no float, indirect call or recursion in the IR; five planted faults are caught without spirv-val."""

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

ROOT = Path(__file__).resolve().parents[2]
for folder in ("wp11_emit_spirv", "wp15_cpu_kernel", "wp16_stdlib_ui", "wp24_const_fold"):
    sys.path.insert(0, str(ROOT / "tests" / folder))
import spirv_rules  # noqa: E402
import wp11_emit_spirv as emitter  # noqa: E402
import wp24_const_fold as folder_tests  # noqa: E402

PROG = ROOT / "tests/wp18_driver/wp18_driver.npk"
GOLDEN = ROOT / "tests/golden/bundles.txt"
SOURCES = [*emitter.CORPUS, *sorted(ROOT.glob("tests/wp1*/cases/*.npksl"))]
# Their blocks have no std layout, or their push constants no room under Vulkan 1.3.
SCALAR_ONLY = {"k02_aggregates", "k06_same_meaning"}
M64 = (1 << 64) - 1
STAGES = {"vertex": (0, 1), "fragment": (1, 16), "compute": (2, 32), "gui_fragment": (3, 16)}


# --- A second reader ---------------------------------------------------------


def xxh64(data: bytes, seed: int) -> int:
    p1, p2, p3, p4, p5 = 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5

    def rot(x: int, r: int) -> int:
        return (x << r | x >> (64 - r)) & M64

    def lane(acc: int, value: int) -> int:
        return rot((acc + value * p2) & M64, 31) * p1 & M64

    n, at = len(data), 0
    if n >= 32:
        v = [(seed + p1 + p2) & M64, (seed + p2) & M64, seed, (seed - p1) & M64]
        stripes = n // 32
        for a, b, c, d in struct.iter_unpack("<4Q", data[:stripes * 32]):
            v = [lane(v[0], a), lane(v[1], b), lane(v[2], c), lane(v[3], d)]
        at = stripes * 32
        h = sum(rot(x, r) for x, r in zip(v, (1, 7, 12, 18))) & M64
        for x in v:
            h = ((h ^ lane(0, x)) * p1 + p4) & M64
    else:
        h = (seed + p5) & M64
    h = (h + n) & M64
    while at + 8 <= n:
        h = (rot(h ^ lane(0, int.from_bytes(data[at:at + 8], "little")), 27) * p1 + p4) & M64
        at += 8
    if at + 4 <= n:
        h = (rot(h ^ int.from_bytes(data[at:at + 4], "little") * p1 & M64, 23) * p2 + p3) & M64
        at += 4
    for byte in data[at:]:
        h = rot(h ^ byte * p5 & M64, 11) * p1 & M64
    h = (h ^ h >> 33) * p2 & M64
    h = (h ^ h >> 29) * p3 & M64
    return h ^ h >> 32


def read_bundle(data: bytes) -> tuple[int, list[tuple[int, int, bytes]]]:
    """Flags, and (kind, offset, bytes) of every section."""
    magic, version, flags, digest, count = struct.unpack_from("<8sIIQI", data)
    assert (magic, version) == (b"NPKSHD01", 1) and flags < 4 and digest == xxh64(data[24:], flags)
    sections, at = [], 28 + 24 * count
    for k in range(count):
        kind, zero, offset, length = struct.unpack_from("<IIQQ", data, 28 + 24 * k)
        assert zero == 0 and offset == (at + 7) // 8 * 8 and not any(data[at:offset])
        sections.append((kind, offset, data[offset:offset + length]))
        at = offset + length
    assert at == len(data)
    return flags, sections


# --- Compiling ---------------------------------------------------------------


def is_gui_only(source: Path) -> bool:
    text = source.read_text()
    return "@gui_fragment" in text and not re.search(r"^@(vertex|fragment|compute)", text, re.M)


def compile_all(binary: Path, how: str, sources: list[Path], out: Path) -> None:
    """`how`: layout, Vulkan version and `d`; the kernels are asked for where there are only @gui_fragment entry points."""
    out.mkdir(parents=True)
    for targets, group in ((31, [s for s in sources if is_gui_only(s)]), (23, [s for s in sources if not is_gui_only(s)])):
        r = subprocess.run([str(binary), "compile", f"{how}{targets}", str(out), *map(str, group)], check=False)
        said = [(s.stem, (out / f"{s.stem}.log").read_text()) for s in group if (out / f"{s.stem}.log").is_file()]
        assert r.returncode == 0, f"compile {how}{targets} exited {r.returncode}: {[(n, t) for n, t in said if t][-1:]}"


def check_bundle(binary: Path, source: Path, out: Path, how: str) -> None:
    name, text = source.stem, re.sub(r"//.*", "", source.read_text())
    data = (out / f"{name}.npkshd").read_bytes()
    flags, sections = read_bundle(data)
    assert flags == (how[0] == "t") + 2 * (how[1] == "3"), f"{name}: flags {flags}"
    r = subprocess.run([str(binary), "load", str(out / f"{name}.npkshd"), str(out / f"{name}.view")], check=False)
    assert r.returncode == 0, f"{name}: the loader refuses the compiler's bundle (exit {r.returncode})"

    def of(kind: int) -> list[bytes]:
        return [b for k, _, b in sections if k == kind]

    entries = [(stage, fn, group) for stage, group, fn in re.findall(r"@(vertex|fragment|compute|gui_fragment)\b\s*(?:@workgroup_size\(([^)]*)\)\s*)?fn (\w+)", text)]
    view = [f"flags {flags}"]
    guis = [e for e in entries if e[0] == "gui_fragment"]
    shared = len(guis) < len(entries)
    rows = iter(of(1))
    for kind, offset, body in sections:
        line = f"{kind} {offset} {len(body)}"
        if kind == 1:
            line += f" {body[20:].decode()} {int.from_bytes(body[4:8], 'little')}"
        view.append(line)
    assert (out / f"{name}.view").read_text().splitlines() == view, f"{name}: the loader finds something else"
    assert len(of(1)) == len(entries), f"{name}: {len(of(1))} entry points, the source has {entries}"
    for (stage, fn, group), row in zip(entries, rows):
        number, module, *size = struct.unpack_from("<5I", row)
        want = guis.index((stage, fn, group)) + shared if stage == "gui_fragment" else 0
        assert (number, module, row[20:].decode()) == (STAGES[stage][0], want, fn), f"{name}: entry point {fn}"
        if stage == "compute" and re.fullmatch(r"[\d, ]+", group):
            numbers = [int(x) for x in group.split(",") if x.strip()]
            assert size == (numbers + [1, 1])[:3], f"{name}: workgroup size {size}"

    # Sections are the files of the same run.
    shader = {p.name.removeprefix(f"{name}.").removesuffix(".spv"): p.read_bytes() for p in out.glob(f"{name}.*.spv")}
    vertex = shader.pop("vert", None)
    order = ([k for k in shader if k == re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper() + "_SPV"][:1] if shared else [])
    order += [re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", fn).upper() + "_SPV" for _, fn, _ in guis]
    assert sorted(order) == sorted(shader), f"{name}: modules {sorted(shader)}, expected {order}"
    assert of(2) == [shader[k] for k in order] and of(3) == ([vertex] if guis else []), f"{name}: SPIR-V in the bundle and in the files differ"
    base = re.sub(r"^(?=\d)", "_", name)
    assert [b.decode() for b in of(6)] == [(out / f"{base}_refl.npk").read_text()], f"{name}: host module"
    kernel = out / f"{base}_cpu_fb.npk"
    assert [b.decode() for b in of(7)] == ([kernel.read_text()] if kernel.is_file() else []), f"{name}: CPU kernels"

    # Bindings as in the source, a @gui_fragment's `params` at 0, 0 of its own module; push constants with their stages.
    every = 0
    for stage, _, _ in entries:
        every |= STAGES[stage][1]
    want_rows = [(int(g), int(b), every, 0xFFFFFFFF) for g, b in re.findall(r"@group\((\d+)\)\s*@binding\((\d+)\)\s*var", text)]
    got_rows = [struct.unpack_from("<6I2Q", b"".join(of(4)), at) for at in range(0, len(b"".join(of(4))), 40)]
    mine = [(g, b, stages, entry) for g, b, _, stages, entry, _, _, _ in got_rows if entry == 0xFFFFFFFF]
    assert mine == want_rows, f"{name}: bindings {mine}, the source has {want_rows}"
    own = [(g, b, entries[entry][0]) for g, b, _, _, entry, _, _, _ in got_rows if entry != 0xFFFFFFFF]
    assert own == [(0, 0, "gui_fragment")] * len(own) and all(r[5] == 0 for r in got_rows)
    # The host module has the same table.
    table = re.findall(r"Binding\{ group: (\d+)u32, binding: (\d+)u32, descriptor_type: (\d+)u32, stages: (\d+)u32, size_bytes: (\d+)i64, runtime_stride: (\d+)i64 \}", of(6)[0].decode())
    assert [tuple(map(int, t)) for t in table] == [(g, b, d, st, size, stride) for g, b, d, st, _, _, size, stride in got_rows], f"{name}: bindings of the host module"
    pushes = [struct.unpack_from("<4I", b"".join(of(5)), at) for at in range(0, len(b"".join(of(5))), 16)]
    assert sum(p[2] != 0xFFFFFFFF for p in pushes) == len(guis) and sum(p[2] == 0xFFFFFFFF for p in pushes) == len(re.findall(r"^.*push_constant.*$", text, re.M)), f"{name}: push constants {pushes}"

    # The `*_spv.npk` module: the same words as constants.
    module = (out / f"{base}_spv.npk").read_text()
    arrays = {n: list(map(int, re.findall(r"(\d+)u32", body))) for n, size, body in ((m[2], m[1], m[3]) for m in re.finditer(r"^pub fixed uint32\[(\d+)\]:(\w+) = \[\n(.*?)\n\];$", module, re.M | re.S))}
    files = {**shader, **({"GUI_VERTEX_SPV": vertex} if guis else {})}
    assert arrays == {k: list(struct.unpack(f"<{len(v) // 4}I", v)) for k, v in files.items()}, f"{name}: words of the Nitpick module"
    for k, v in files.items():
        if "d" not in how:
            spirv_rules.check_module(v, "std" if how[0] == "t" else "scalar", f"{name}.{k}")


def check_npk_modules(out: Path, sources: list[Path], work: Path) -> int:
    """A program that adds up the words of every module of `sources`."""
    work.mkdir()
    imports, sums, want = [], [], 0
    for source in sources:
        base = re.sub(r"^(?=\d)", "_", source.stem)
        shutil.copy2(out / f"{base}_spv.npk", work)
        for name, count in re.findall(r"^pub fixed uint32\[\d+\]:(\w+) = \[()$", (work / f"{base}_spv.npk").read_text(), re.M):
            if name == "GUI_VERTEX_SPV":
                continue
            imports.append(f'use "./{base}_spv.npk".{{{name}}};')
            words = (out / f"{source.stem}.{name}.spv").read_bytes()
            sums.append(f"    s = s +% (raw add_up({name}[0i64...{len(words) // 4}i64]));")
            want += sum(struct.unpack(f"<{len(words) // 4}I", words))
    failsafe = PROG.read_text()
    failsafe = re.sub(r"        \(EShd.*\n", "", failsafe[failsafe.index("func:failsafe"):])
    (work / "adds.npk").write_text("mod:adds;\n" + "\n".join(imports) + """
func:add_up = int64(fixed uint32[]:w) never fails {
    int64:s = 0i64;
    int64:i = 0i64;
    while (i < w.len) decreases (w.len - i) { s = s +% (w[i] => int64); i = i +% 1i64; }
    pass s;
};
func:main = int32(cstring[]:argv) {
    int64:s = 0i64;
""" + "\n".join(sums) + f"\n    if (s != {want}i64) {{ exit 1i32; }}\n    exit 0i32;\n}};\n" + failsafe)
    binary = emitter.build_o0(work / "adds.npk", work / "bin")
    assert subprocess.run([str(binary)], check=False).returncode == 0, "the words of the Nitpick modules are not those of the .spv files"
    return len(sums)


def golden_lines(out: Path, names: list[str], how: str) -> list[str]:
    return [f"{int.from_bytes((out / f'{n}.npkshd').read_bytes()[16:24], 'little'):016x} {how} {n}" for n in names]


def check_all(binary: Path, work: Path) -> tuple[int, int, list[str]]:
    rand, _ = folder_tests.random_shaders(work / "random")
    lines, count = [], 0
    for how, sources in (("s4", [*SOURCES, *rand]), ("t3", [s for s in SOURCES if s.stem not in SCALAR_ONLY]), ("s4d", SOURCES)):
        out = work / how
        compile_all(binary, how, sources, out)
        for source in sources:
            check_bundle(binary, source, out, how)
        count += len(sources)
        lines += golden_lines(out, [s.stem for s in SOURCES if s in sources], how)
    small = sorted((work / "s4").glob("*.npkshd"), key=lambda p: p.stat().st_size)
    r = subprocess.run([str(binary), "damaged", "3", "20000", *map(str, (small[0], small[len(small) // 4]))], check=False)
    assert r.returncode == 0, f"damaged bundles: exit {r.returncode} (40: a flipped bit is accepted, 41, 42: a wrong length, 43: a file the writer cannot write; over 90: a trap)"
    return count, check_npk_modules(work / "s4", SOURCES[::3], work / "npk"), lines


def spirv_val(work: Path) -> str:
    tool = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val")
    if not tool:
        return "spirv-val SKIPPED (not installed)"
    loop = 'v="$1"; f="$2"; shift 2; for m; do o=$("$v" --target-env vulkan1.3 $f "$m" 2>&1) || { echo "$m: $o"; exit 1; }; done'
    n = 0
    for how, flag in (("s4", "--scalar-block-layout"), ("t3", ""), ("s4d", "--scalar-block-layout")):
        files = sorted((work / how).glob("*.spv"))
        r = subprocess.run(["sh", "-c", loop, "sh", tool, flag, *map(str, files)], text=True, capture_output=True, check=False)
        assert r.returncode == 0, r.stdout
        n += len(files)
    return f"{n} SPIR-V modules valid under spirv-val"


# (name, file, target, replacement)
FAULTS = [
    ("flags_unguarded", "npkshd_format.npk", "xxh64(file[24i64...n], flags => uint64)", "xxh64(file[24i64...n], (raw read_u32(file, 12i64)) => uint64 & 2u64)"),
    ("tail_not_hashed", "npkshd_format.npk", "        h = h ^ ((b[p] => uint64) *% P5);\n", ""),
    ("sections_past_the_end", "npkshd_format.npk", "    if (at != n) { fail EShdBundleCorrupt; } ", "    "),
    ("gui_in_the_shared_module", "compiler_driver.npk", "spirv_module: is (gui) : next_module : 0u32,", "spirv_module: 0u32,"),
    ("array_length_forgotten", "compiler_driver.npk", "                    size = plan.structs[sp => int64].runtime_array_offset;\n", ""),
]


def caught(item: tuple[str, str, str, str], work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src/api_cli" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp18_driver").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp18_driver")
    (copy / "src/api_cli" / file).write_text(source.replace(target, repl), encoding="utf-8")
    binary = emitter.build_o0(copy / "tests/wp18_driver" / PROG.name, copy / "bin")
    try:
        code = subprocess.run([str(binary)], check=False).returncode
        assert code == 0, f"unit test {code}"
        check_all(binary, copy)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    update = sys.argv[1:] == ["--update-golden"]
    assert update or not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp18-") as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        work = Path(tmp)
        faults = [] if update else [pool.submit(caught, f, work) for f in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        for level in ("O0", "O2"):
            code = subprocess.run([f"{prefix}.{level}"], check=False).returncode
            assert code == 0, f"{level}: unit test {code}"
            (work / level).mkdir()
        slow = pool.submit(check_all, Path(f"{prefix}.O0"), work / "O0")
        n_bundles, n_modules, lines = check_all(Path(f"{prefix}.O2"), work / "O2")
        assert slow.result()[2] == lines, "-O0 and -O2 write different bundles"
        if update:
            GOLDEN.write_text("\n".join(lines) + "\n")
        want = GOLDEN.read_text().splitlines()
        assert lines == want, f"bundles that changed (see this file's header): {[a for a in lines if a not in want][:8]}"
        val_note = spirv_val(work / "O2")
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("compiler_driver", "npkshd_format", "shader_analysis"), 35)
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP18_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-18 PASS (PORT-SHD-11, AT-SHD-19): {n_bundles} bundles read back by a second reader, {len(lines)} equal the goldens, {val_note}, "
        f"{n_modules} SPIR-V constants of *_spv.npk modules add up, every flipped bit and wrong length refused, made-up section tables never trap, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(messages)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
