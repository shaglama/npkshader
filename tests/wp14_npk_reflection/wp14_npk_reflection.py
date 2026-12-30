#!/usr/bin/env python3
"""WP-SHD-14 (PORT-SHD-09, AT-SHD-16, Tier 0 part): verifies src/backends/emit_npk_reflection.npk.

  - Builds wp14_npk_reflection.npk with scripts/build.sh and runs it at -O0 and -O2: its unit tests, then
    the host module of every corpus shader, every shader of wp11's cases/ and of cases/ here, under both
    block layouts. The two builds must write identical text.
  - Reads each generated module on its own terms: member offsets recomputed from the member types equal the
    published `_OFFSET`s and `_BYTES`, and tables written by hand from the layout rules hold for r03.
  - Compares the offsets with the `Offset` decorations of the emitted SPIR-V (tests/golden/spirv), binding
    by binding, so the host structs and the GPU blocks of the corpus are proven equal, not only planned so.
  - Compiles every generated module with `npkc --extra-picky=no-wildx`, and shows that a struct of another
    size does not compile. r01 holds every reserved word and prelude type name NpkSL accepts.
  - Builds and runs a host program (consumer/knob_face.npk.in) against the module of r02 in both layouts.
  - Three modules equal the goldens in tests/golden/refl. After a deliberate change:
        python3 tests/wp14_npk_reflection/wp14_npk_reflection.py --update-golden
  - The generator's LLVM IR has no float, no indirect call and no recursion; NIKOS proves both harnesses;
    six planted faults are caught without the goldens."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import spirv_rules  # noqa: E402
from wp11_emit_spirv import FLOAT_RE, FUNCTION_RE, INDIRECT_RE, NAME_RE, build_o0  # noqa: E402

HERE = ROOT / "tests/wp14_npk_reflection"
PROG = HERE / "wp14_npk_reflection.npk"
GENERATOR = ROOT / "src/backends/emit_npk_reflection.npk"
GOLDEN = ROOT / "tests/golden/refl"
SPIRV_GOLDEN = ROOT / "tests/golden/spirv"
CORPUS = [*sorted((ROOT / "tests/corpus").glob("*.npksl")), *sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl"))]
SOURCES = [*CORPUS, *sorted((ROOT / "tests/wp11_emit_spirv/cases").glob("*.npksl")),
           *sorted((HERE / "cases").glob("*.npksl"))]
GOLDENS = ("g04_gui_bounded_loop_sdf_scalar_refl", "r02_gui_params_std_refl", "r03_layouts_std_refl")

MEMBER_RE = re.compile(r"^    (\w+?)(?:\[(\d+)\])?:(\w+);(?:    // (\d+): .*)?$")
CONST_RE = re.compile(r"^pub fixed int64:(\w+) = (\d+)i64;$", re.M)
FAILSAFE = (HERE / "consumer/knob_face.npk.in").read_text()
FAILSAFE = FAILSAFE[FAILSAFE.index("func:failsafe"):]

# Offsets of cases/r03_layouts.npksl, by hand from blueprint section 3. (struct, bytes, member offsets)
BY_HAND = {
    "scalar": [("Light", 24, [0, 12, 16]), ("Grid", 220, [0, 72, 168, 216]), ("Same", 32, [0, 16]),
               ("Items", 16, [0, 4, 16]), ("Bare", 0, [0]), ("Push", 80, [0, 64, 76])],
    "std": [("LightStd140", 48, [0, 12, 16]), ("GridStd140", 368, [0, 96, 288, 352]),
            ("LightStd430", 32, [0, 12, 16]), ("GridStd430", 304, [0, 96, 224, 288]), ("Same", 32, [0, 16]),
            ("Items", 32, [0, 16, 32]), ("Bare", 0, [0]), ("Push", 80, [0, 64, 76])],
}


def generate(binary: Path, out: Path) -> dict[str, str]:
    """Runs the program over all sources; returns module name -> text. The modules stay in `out`."""
    out.mkdir()
    shutil.copy2(ROOT / "src/rt/q16_rt.npk", out)
    args = ["./q16_rt.npk"]
    for s in SOURCES:
        for lay in ("scalar", "std"):
            args += ([str(s)] if lay == "scalar" else []) + [f"{s.stem}_{lay}_refl", str(out / f"{s.stem}_{lay}_refl.npk")]
    r = subprocess.run([str(binary), *args], capture_output=True, check=False)
    if r.returncode != 0:
        at = SOURCES[r.returncode - 100] if 100 <= r.returncode < 100 + len(SOURCES) else None
        note = f"; {at.stem}: {(out / f'{at.stem}_scalar_refl.npk').read_text()[:300]}" if at else ""
        raise AssertionError(f"{binary.name} exited {r.returncode}{note}")
    return {p.stem: p.read_text() for p in sorted(out.glob("*_refl.npk"))}


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper()


def structs_of(text: str) -> dict[str, list[tuple[str, int, str, int | None]]]:
    """Struct name -> (type, count, member, offset written beside it)."""
    found = {}
    for name, body in re.findall(r"^pub struct:(\w+) = \{\n(.*?)^\};$", text, re.M | re.S):
        members = []
        for line in body.splitlines():
            m = MEMBER_RE.match(line)
            if m:
                members.append((m[1], int(m[2] or 1), m[3], None if m[4] is None else int(m[4])))
            else:
                assert line.startswith("    // then, to the end of the buffer: ") or ":" in line, line
        found[name] = members
    return found


def check_text(name: str, text: str) -> dict[str, list[int]]:
    """Recomputes every host struct from its member types. Returns struct -> offsets of the shader's members."""
    structs, consts, sizes, offsets = structs_of(text), dict(CONST_RE.findall(text)), {}, {}
    for st, members in structs.items():
        if f"{snake(st)}_BYTES" not in consts:
            continue                                    # tables and Q16.16 twins publish no layout
        at, own = 0, []
        for ty, count, member, noted in members:
            size = {"flt32": 4, "int32": 4, "uint32": 4}.get(ty) or sizes[ty]
            if noted is not None:
                assert noted == at, f"{name}: {st}.{member} is said to be at {noted}, Nitpick places it at {at}"
                own.append(at)
            at += size * count
        sizes[st] = at
        assert int(consts[f"{snake(st)}_BYTES"]) == at, f"{name}: {st} has {at} bytes, not {consts[f'{snake(st)}_BYTES']}"
        offsets[st] = own
    # `_OFFSET` constants follow each struct in member order, runtime arrays included.
    published: dict[str, list[int]] = {}
    current = None
    for const, value in CONST_RE.findall(text):
        if const.endswith("_BYTES"):
            current = const[:-6]
            published.setdefault(current, [])
        elif const.endswith("_OFFSET") and current and const.startswith(current + "_"):
            published[current].append(int(value))
    for st, own in offsets.items():
        if st.endswith("Vertex") and f"]:{snake(st)}_ATTRIBUTES = [" in text:
            continue                                    # offsets are in its attribute table
        assert published[snake(st)][:len(own)] == own, f"{name}: {st} publishes {published[snake(st)]}, its members are at {own}"
    return published


def spirv_blocks(data: bytes) -> dict[tuple[int, int] | str, list[int]]:
    """(set, binding) or "push" -> member offsets of the block, from the words."""
    import struct as st
    words = st.unpack(f"<{len(data) // 4}I", data)
    pointee, var_type, storage, dec, off = {}, {}, {}, {}, {}
    for op, a in spirv_rules.instructions(words):
        if op == 32:
            pointee[a[0]] = a[2]
        elif op == 59:
            var_type[a[1]], storage[a[1]] = a[0], a[2]
        elif op == 71:
            dec.setdefault(a[0], {})[a[1]] = a[2:]
        elif op == 72 and a[2] == spirv_rules.OFFSET:
            off.setdefault(a[0], {})[a[1]] = a[3]
    blocks = {}
    for v, sc in storage.items():
        block = pointee[var_type[v]]
        if sc in (spirv_rules.UNIFORM, spirv_rules.STORAGE):
            blocks[dec[v][spirv_rules.SET][0], dec[v][spirv_rules.BINDING][0]] = [off[block][i] for i in sorted(off[block])]
        elif sc == spirv_rules.PUSH:
            blocks["push"] = [off[block][i] for i in sorted(off[block])]
    return blocks


def check_against_spirv(texts: dict[str, str], offsets: dict[str, dict[str, list[int]]]) -> int:
    compared = 0
    for shader in CORPUS:
        for lay in ("scalar", "std"):
            golden = SPIRV_GOLDEN / f"{shader.stem}.std.spv"
            if lay == "scalar" or not golden.is_file():
                golden = SPIRV_GOLDEN / f"{shader.stem}.spv"
            module = f"{shader.stem}_{lay}_refl"
            text = texts[module]
            named = {(int(g), int(b)): t for t, g, b in re.findall(
                r"^// [\w]+: (\w+)\npub fixed int64:\w+_GROUP = (\d+)i64;\npub fixed int64:\w+_BINDING = (\d+)i64;$", text, re.M)}
            push = re.search(r"^// \w+: (\w+)\npub fixed int64:\w+_PUSH_CONSTANT_BYTES", text, re.M)
            for where, want in spirv_blocks(golden.read_bytes()).items():
                if where == "push" and "@gui_fragment\n" in shader.read_text():
                    assert want == [0, 8] and re.search(r"flt32\[2\]:rect_px;.*\n    flt32:time_s;", text), module
                else:
                    host = push[1] if where == "push" else named[where]
                    assert offsets[module][snake(host)] == want, f"{module}: {host} at {where}: host {offsets[module][snake(host)]}, SPIR-V {want}"
                compared += 1
    return compared


def check_by_hand(texts: dict[str, str], offsets: dict[str, dict[str, list[int]]]) -> None:
    for lay, table in BY_HAND.items():
        module = f"r03_layouts_{lay}_refl"
        consts = dict(CONST_RE.findall(texts[module]))
        for st, size, want in table:
            assert f"{snake(st)}_BYTES" in consts, f"{module}: no host struct {st}"
            assert int(consts[f"{snake(st)}_BYTES"]) == size, f"{module}: {st} is {consts[f'{snake(st)}_BYTES']} bytes, by hand {size}"
            assert offsets[module][snake(st)] == want, f"{module}: {st} members at {offsets[module][snake(st)]}, by hand {want}"
        host_structs = {s for s in structs_of(texts[module]) if f"{snake(s)}_BYTES" in consts and s != "VsMainVertex"}
        assert host_structs == {s for s, size, _ in table if size}, f"{module}: host structs {host_structs}"
        rows = re.findall(r"Binding\{ group: (\d+)u32, binding: (\d+)u32, descriptor_type: (\d+)u32, stages: (\d+)u32, size_bytes: (\d+)i64, runtime_stride: (\d+)i64 \}", texts[module])
        u, s, light = (("220", "220", "24") if lay == "scalar" else ("368", "304", "32"))
        items, vec3 = ("16", "12") if lay == "scalar" else ("32", "16")
        assert [r[:3] + r[4:] for r in rows] == [
            ("0", "0", "6", u, "0"), ("0", "1", "7", s, "0"), ("0", "2", "6", "32", "0"), ("0", "3", "7", "32", "0"),
            ("1", "0", "7", items, light), ("1", "7", "7", "0", vec3), ("2", "0", "2", "0", "0"), ("2", "1", "0", "0", "0"), ("2", "2", "3", "0", "0"),
        ], f"{module}: binding table {rows}"
        assert {r[3] for r in rows} == {"49"}, f"{module}: a binding belongs to every stage of the module (1 | 16 | 32)"
        attrs = re.findall(r"VertexAttribute\{ location: (\d+)u32, format: (\d+)u32, offset: (\d+)u32 \}", texts[module])
        assert attrs == [("0", "106", "0"), ("3", "103", "12"), ("5", "107", "20"), ("6", "100", "36"), ("7", "102", "40")], attrs
        assert "pub fixed uint32[3]:CS_MAIN_WORKGROUP_SIZE = [8u32, 4u32, 1u32];" in texts[module]
        assert 'pub fixed string:VS_MAIN_ENTRY_NAME = "vsMain";' in texts[module]


def check_reserved_names() -> int:
    """r01 still holds every name the compiler's two tables list, as far as NpkSL accepts them."""
    types = (ROOT / "src/contracts/ast_types.npk").read_text()
    words = set(re.findall(r'string_equals\(text, "(\w+)"\)', types[types.index("pub func:is_nitpick_reserved_word"):]))
    prelude = set(re.findall(r'"(\w+)"', re.search(r":NAMES = \[(.*?)\];", GENERATOR.read_text(), re.S)[1]))
    lexer = set(re.findall(r'"(\w+)"', (ROOT / "src/frontend/lexer_wgsl.npk").read_text()))
    case = (HERE / "cases/r01_reserved_names.npksl").read_text()
    missing = (words - lexer) - set(re.findall(r"^    (\w+): f32,$", case, re.M)) | (prelude - lexer) - set(re.findall(r"^struct (\w+) \{ x", case, re.M))
    assert not missing, f"cases/r01_reserved_names.npksl lacks {sorted(missing)}"
    return len(words - lexer) + len(prelude - lexer)


def npkc(source: Path) -> subprocess.CompletedProcess:
    tool = shutil.which(os.environ.get("NPKC") or "npkc") or str(Path.home() / ".local/bin/npkc")
    return subprocess.run([tool, "--extra-picky=no-wildx", str(source), "-o", str(source.with_suffix(".ll"))], text=True, capture_output=True, check=False)


def check_compiles(directory: Path, modules: list[str]) -> None:
    """One program that imports every module; then one module with a member too few."""
    uses = "".join(f'use "./{m}.npk".{{{m}_layout_holds}};\n' for m in modules)
    calls = "".join(f"    if (!(raw {m}_layout_holds())) {{ exit 1i32; }}\n" for m in modules)
    (directory / "all_modules.npk").write_text(f"mod:all_modules;\n{uses}func:main = int32(cstring[]:argv) {{\n{calls}    exit 0i32;\n}};\n{FAILSAFE}")
    r = npkc(directory / "all_modules.npk")
    assert r.returncode == 0, f"generated modules do not compile:\n{(r.stdout + r.stderr)[:1500]}"
    assert "NITPICK" not in r.stdout + r.stderr, r.stdout + r.stderr

    short = (directory / "g04_gui_bounded_loop_sdf_scalar_refl.npk").read_text()
    assert short.count("flt32[4]:fg_color;") == 1
    (directory / "short_refl.npk").write_text(short.replace("flt32[4]:fg_color;", "flt32[3]:fg_color;").replace("mod:g04_gui_bounded_loop_sdf_scalar_refl;", "mod:short_refl;"))
    (directory / "short_user.npk").write_text(f'mod:short_user;\nuse "./short_refl.npk".{{BADGE_PARAMS_BYTES}};\nfunc:main = int32(cstring[]:argv) {{ exit (BADGE_PARAMS_BYTES =>! int32); }};\n{FAILSAFE}')
    r = npkc(directory / "short_user.npk")
    assert r.returncode != 0 and "NITPICK-TYPE-069" in r.stdout + r.stderr, "a host struct of the wrong size compiled"


def check_consumer(directory: Path, optimized: bool) -> None:
    template = (HERE / "consumer/knob_face.npk.in").read_text()

    def one(lay: str) -> None:
        source = directory / f"knob_face_{lay}.npk"
        source.write_text(template.replace("@LAYOUT@", lay).replace("@TABLE@", f"R02_GUI_PARAMS_{lay.upper()}"))
        if optimized:
            r = subprocess.run([str(ROOT / "scripts/build.sh"), "-o", str(directory / f"bin_{lay}"), str(source)], text=True, capture_output=True, check=False)
            assert r.returncode == 0, r.stderr
            programs = [f"{r.stdout.strip()}.O0", f"{r.stdout.strip()}.O2"]
        else:
            programs = [str(build_o0(source, directory / f"bin_{lay}"))]
        for p in programs:
            rc = subprocess.run([p], check=False).returncode
            assert rc == 0, f"host program {Path(p).name} ({lay}) exited {rc}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, ("scalar", "std")))


def check_modules(directory: Path, texts: dict[str, str], optimized: bool) -> int:
    offsets = {n: check_text(n, t) for n, t in texts.items()}
    check_by_hand(texts, offsets)
    compared = check_against_spirv(texts, offsets)
    check_compiles(directory, list(texts))
    check_consumer(directory, optimized)
    return compared


def check_goldens(texts: dict[str, str]) -> None:
    have = {p.stem: p.read_text() for p in GOLDEN.glob("*.npk")}
    assert set(have) == set(GOLDENS), f"goldens to add or remove: {sorted(set(have) ^ set(GOLDENS))}"
    changed = [n for n in GOLDENS if have[n] != texts[n]]
    assert not changed, f"generated text differs from the goldens (see this file's header): {changed}"


def check_ir(ll_path: Path) -> int:
    fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(ll_path.read_text(encoding="utf-8"))}
    fns = {k: v for k, v in fns.items() if k.startswith(("npk.emit_npk_reflection.", "npk.text_out.")) and ".vt." not in k}
    assert len(fns) >= 40, f"expected >= 40 generator functions in the IR, found {len(fns)}"
    for what, pattern in (("floating-point op", FLOAT_RE), ("indirect call", INDIRECT_RE)):
        found = [f"{nm}: {ln.strip()}" for nm, body in fns.items() for ln in body.splitlines() if pattern.search(ln.split('c"')[0])]
        assert not found, f"{what} in the generator's IR:\n  " + "\n  ".join(found[:10])
    graph = {nm: {a or b for a, b in NAME_RE.findall(body)} & fns.keys() for nm, body in fns.items()}
    for root in graph:
        seen: set[str] = set()
        todo = list(graph[root])
        while todo:
            cur = todo.pop()
            assert cur != root, f"recursion in the generator's IR involving {root}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(fns)


def without_unused_runtime(ll_path: Path, out: Path) -> Path:
    """The program without the q16_rt functions nothing outside q16_rt reaches. NIKOS cannot read their
    vector compares, and it analyzes only what the harness reaches, so it loses nothing by not seeing them.
    (WP-SHD-33 proves the runtime itself.)"""
    text = ll_path.read_text(encoding="utf-8")
    bodies = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(text)}
    runtime = {n for n in bodies if n.startswith("npk.q16_rt.")}
    outside = FUNCTION_RE.sub(lambda m: "" if (m[1] or m[2]) in runtime else m[0], text)
    used, todo = set(), [a or b for a, b in NAME_RE.findall(outside)]
    while todo:
        n = todo.pop()
        if n in runtime and n not in used:
            used.add(n)
            todo += [a or b for a, b in NAME_RE.findall(bodies[n])]
    assert used and used < runtime, "expected some q16_rt functions in use and some not"
    out.mkdir()
    trimmed = out / ll_path.name
    trimmed.write_text(FUNCTION_RE.sub(lambda m: "" if (m[1] or m[2]) in runtime - used else m[0], text), encoding="utf-8")
    return trimmed


def check_nikos(ll_path: Path) -> str:
    def run(*entry: str) -> str:
        r = subprocess.run([str(ROOT / "scripts/verify_nikos.sh"), str(ll_path), *entry], text=True, capture_output=True, check=False)
        assert r.returncode == 0, f"verify_nikos.sh failed:\n{r.stdout}\n{r.stderr}"
        return r.stdout

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(lambda e: run(*e), [(), ("npk.wp14_npk_reflection.nikos_symbolic_reflection_harness",)]))
    if "SKIPPED" in outs[0]:
        return "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
    for out in outs:
        assert "The program is SAFE on this entry point" in out and "0 errors, 0 unproven" in out, out
    line = next(ln for ln in outs[1].splitlines() if "The program is SAFE" in ln)
    return f"concrete + symbolic {line.split(':', 1)[1].strip()}"


# (name, target, replacement)
FAULTS = [
    ("padding_left_out", "        drop put_pad(@body, @members, fl.pad_before_u32s);\n", ""),
    ("reserved_word_kept", "func:host_member_name = string(string:name) never fails {\n    if (raw is_nitpick_reserved_word(name)) {",
     "func:host_member_name = string(string:name) never fails {\n    if (false) {"),
    ("stride_ignored", "at = at +% ((rest % c) *% s.steps[d]);", "at = (at *% 1i64) +% (rest % c);"),
    ("range_rounded_outwards", "lo = raw int_from_f32_bits(m.range_lo_bits, true);", "lo = raw int_from_f32_bits(m.range_lo_bits, false);"),
    ("stages_of_last_entry", "stages = stages | (raw stage_flag(ir.entries[e].stage));", "stages = raw stage_flag(ir.entries[e].stage);"),
    ("std140_struct_reused", "func:same_host_layout = bool(ReflWriter->:w, NpkShaderIR->:ir, ModuleLayoutPlan->:plan, StructLayoutPlan:a, StructLayoutPlan:b) never fails {\n",
     "func:same_host_layout = bool(ReflWriter->:w, NpkShaderIR->:ir, ModuleLayoutPlan->:plan, StructLayoutPlan:a, StructLayoutPlan:b) never fails {\n    if (a.field_count > 0i32) { pass true; }\n"),
]


def caught(item: tuple[str, str, str], work: Path) -> str:
    name, target, repl = item
    source = GENERATOR.read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in the generator"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp14_npk_reflection").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp14_npk_reflection")
    (copy / "src/backends/emit_npk_reflection.npk").write_text(source.replace(target, repl), encoding="utf-8")
    exe = build_o0(copy / "tests/wp14_npk_reflection/wp14_npk_reflection.npk", copy / "bin")
    try:
        check_modules(copy / "out", generate(exe, copy / "out"), optimized=False)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    update = sys.argv[1:] == ["--update-golden"]
    assert update or not sys.argv[1:], __doc__
    n_names = check_reserved_names()
    with tempfile.TemporaryDirectory(prefix="npkshader-wp14-") as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        work = Path(tmp)
        faults = [] if update else [pool.submit(caught, f, work) for f in FAULTS]
        built = subprocess.run([str(ROOT / "scripts/build.sh"), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        texts = generate(Path(f"{prefix}.O0"), work / "o0")
        assert generate(Path(f"{prefix}.O2"), work / "o2") == texts, "-O0 and -O2 write different text"
        compared = check_modules(work / "o0", texts, optimized=True)
        if update:
            GOLDEN.mkdir(parents=True, exist_ok=True)
            for n in GOLDENS:
                (GOLDEN / f"{n}.npk").write_text(texts[n])
        check_goldens(texts)
        n_fns = check_ir(Path(f"{prefix}.ll"))
        nikos_note = check_nikos(without_unused_runtime(Path(f"{prefix}.ll"), work / "nikos"))
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP14_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-14 PASS (PORT-SHD-09, AT-SHD-16 Tier 0): {len(texts)} host modules compile with no-wildx ({len(SOURCES)} shaders, scalar and std), "
        f"{compared} blocks equal the emitted SPIR-V offsets, {n_names} reserved names handled, host program runs under both layouts, "
        f"a wrong struct size does not compile, {len(GOLDENS)} goldens equal, {n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, "
        f"{len(messages)}/{len(FAULTS)} planted faults caught, {nikos_note}"
    )


if __name__ == "__main__":
    main()
