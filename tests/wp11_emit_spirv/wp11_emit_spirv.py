#!/usr/bin/env python3
"""WP-SHD-11 (PORT-SHD-06, AT-SHD-12): verifies src/backends/emit_spirv_1_6.npk.

  - Builds wp11_emit_spirv.npk with scripts/build.sh and runs it at -O0 and -O2: its unit tests, then
    every shader of the corpus, of src/api_cli/stdlib_ui and of cases/ through the whole pipeline under both block layouts.
    The two builds must write identical files.
  - The corpus modules and the `@gui_fragment` vertex module equal the goldens in tests/golden/spirv
    (a `.std.spv` golden exists only where the `std` layout differs). After a deliberate change:
        python3 tests/wp11_emit_spirv/wp11_emit_spirv.py --update-golden
    and say in the commit why the words changed.
  - Every module follows spirv_rules.py, and passes `spirv-val` for Vulkan 1.3 and 1.4 where that tool
    is installed (on PATH, or named by SPIRV_VAL); without it the test says so.
  - The emitter's LLVM IR has no float, no indirect call and no recursion; NIKOS proves both harnesses.
  - Six planted faults in copies of the emitter are caught without the goldens or spirv-val."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spirv_rules  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/build.sh"
VERIFY_NIKOS_SH = ROOT / "scripts/verify_nikos.sh"
PROG = ROOT / "tests/wp11_emit_spirv/wp11_emit_spirv.npk"
CASES = ROOT / "tests/wp11_emit_spirv/cases"
CORPUS = [*sorted((ROOT / "tests/corpus").glob("*.npksl")), *sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl"))]
GOLDEN = ROOT / "tests/golden/spirv"
EMITTER = ROOT / "src/backends/emit_spirv_1_6.npk"
BLOCK_ORDER = ROOT / "src/contracts/block_order.npk"

FLOAT_RE = re.compile(
    r"\b(?:half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|"
    r"f(?:add|sub|mul|div|rem|neg|cmp)|fp(?:to[su]i|ext|trunc)|[su]itofp)\b"
)
INDIRECT_RE = re.compile(r"\b(?:call|invoke)\b[^@(]*%[\w.]+\(")
FUNCTION_RE = re.compile(r'^define [^@\n]*@(?:"([^"\n]+)"|([\w.$]+))\((.*?)^\}$', re.M | re.S)
NAME_RE = re.compile(r'@(?:"([^"\n]+)"|([\w.$]+))')


def emit(binary: Path, out: Path) -> dict[str, bytes]:
    """Runs the program over the corpus and the cases; returns module name -> bytes."""
    out.mkdir()
    sources = [*CORPUS, *sorted(CASES.glob("*.npksl"))]
    args = [str(out / "gui_vertex.spv")]
    for s in sources:
        args += [str(s), str(out / f"{s.stem}.scalar.spv"), str(out / f"{s.stem}.std.spv")]
    r = subprocess.run([str(binary), *args], capture_output=True, check=False)
    if r.returncode != 0:
        at = sources[r.returncode - 100] if 100 <= r.returncode < 100 + len(sources) else None
        note = f"; {at.stem}: {(out / f'{at.stem}.scalar.spv').read_bytes()[:300]!r}" if at else ""
        raise AssertionError(f"{binary.name} exited {r.returncode}{note}")
    return {p.name: p.read_bytes() for p in sorted(out.glob("*.spv"))}


def check_rules(modules: dict[str, bytes]) -> None:
    facts = {n: spirv_rules.check_module(d, "std" if n.endswith(".std.spv") else "scalar", n) for n, d in modules.items()}
    for lay in ("scalar", "std"):
        def of(case: str) -> spirv_rules.Facts:
            return next(f for n, f in facts.items() if n.startswith(case) and n.endswith(f".{lay}.spv"))

        def kinds(f: spirv_rules.Facts, entry: str) -> list[int]:
            return sorted(f.storage[v] for v in f.interfaces[entry])

        # One helper instance per set of textures it is called with, shared by equal calls.
        assert of("e03").functions == 1 + 2 + 2 + 2, of("e03").functions
        # Every `discard` of the source demotes, and `@gui_fragment` is always `main`.
        assert of("e06").demotes == (CASES / "e06_discard.npksl").read_text().count("discard;"), of("e06").demotes
        assert set(of("e10").interfaces) == {"main"}
        # Each entry point lists what its own calls reach: 1 input, 2 output, 3 uniform, ... by storage class.
        many = of("e09")
        assert many.execution_models == {"vs": 0, "fs": 4, "cs": 5}
        assert kinds(many, "vs") == [1, 1, 2, 3, 3, 3, 3, 12], kinds(many, "vs")
        assert kinds(many, "fs") == [0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3], kinds(many, "fs")
        assert kinds(many, "cs") == [1, 2, 9, 12], kinds(many, "cs")
        # Unused `rect_px`, `time_s` and `params` declare nothing.
        assert kinds(of("e10"), "main") == [1, 2, 3, 9]
        assert kinds(of("e11"), "main") == [1, 3]


def golden_files(modules: dict[str, bytes]) -> dict[str, bytes]:
    want = {"gui_vertex.spv": modules["gui_vertex.spv"]}
    for s in CORPUS:
        scalar, std = modules[f"{s.stem}.scalar.spv"], modules[f"{s.stem}.std.spv"]
        want[f"{s.stem}.spv"] = scalar
        if std != scalar:
            want[f"{s.stem}.std.spv"] = std
    return want


def check_goldens(modules: dict[str, bytes]) -> int:
    want = golden_files(modules)
    have = {p.name: p.read_bytes() for p in GOLDEN.glob("*.spv")}
    assert set(have) == set(want), f"goldens to add or remove: {sorted(set(have) ^ set(want))}"
    changed = [n for n in want if want[n] != have[n]]
    assert not changed, f"SPIR-V words differ from the goldens (see this file's header): {changed}"
    return len(want)


def spirv_val(directory: Path, names: list[str]) -> str:
    tool = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val")
    if not tool:
        return "spirv-val SKIPPED (not installed)"
    version = subprocess.run([tool, "--version"], text=True, capture_output=True, check=True).stdout.splitlines()[0]

    def one(job: tuple[str, str]) -> str:
        name, env = job
        flags = [] if name.endswith(".std.spv") else ["--scalar-block-layout"]
        r = subprocess.run([tool, "--target-env", env, *flags, str(directory / name)], text=True, capture_output=True, check=False)
        return "" if r.returncode == 0 and not (r.stdout + r.stderr).strip() else f"{name} ({env}): {r.stdout}{r.stderr}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        bad = [m for m in pool.map(one, [(n, e) for n in names for e in ("vulkan1.3", "vulkan1.4")]) if m]
    assert not bad, "spirv-val:\n" + "\n".join(bad[:10])
    return f"{version.split(',')[0]}: {len(names)} modules valid for Vulkan 1.3 and 1.4"


def check_ir(ll_path: Path, modules: tuple[str, ...] = ("emit_spirv_1_6", "spirv_ops", "block_order"), at_least: int = 60) -> int:
    fns = {m[1] or m[2]: m[3] for m in FUNCTION_RE.finditer(ll_path.read_text(encoding="utf-8"))}
    fns = {k: v for k, v in fns.items() if k.startswith(tuple(f"npk.{m}." for m in modules)) and ".vt." not in k}
    assert len(fns) >= at_least, f"expected >= {at_least} functions of {modules} in the IR, found {len(fns)}"
    for what, pattern in (("floating-point op", FLOAT_RE), ("indirect call", INDIRECT_RE)):
        found = [f"{nm}: {ln.strip()}" for nm, body in fns.items() for ln in body.splitlines() if pattern.search(ln)]
        assert not found, f"{what} in the IR:\n  " + "\n  ".join(found[:10])
    graph = {nm: {a or b for a, b in NAME_RE.findall(body)} & fns.keys() for nm, body in fns.items()}
    for root in graph:
        seen: set[str] = set()
        todo = list(graph[root])
        while todo:
            cur = todo.pop()
            assert cur != root, f"recursion in the IR involving {root}"
            if cur not in seen:
                seen.add(cur)
                todo.extend(graph[cur])
    return len(fns)


def check_nikos(ll_path: Path, symbolic: str = "npk.wp11_emit_spirv.nikos_symbolic_spirv_harness") -> str:
    def run(*entry: str) -> str:
        r = subprocess.run([str(VERIFY_NIKOS_SH), str(ll_path), *entry], text=True, capture_output=True, check=False)
        assert r.returncode == 0, f"verify_nikos.sh failed:\n{r.stdout}\n{r.stderr}"
        return r.stdout

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(lambda e: run(*e), [(), (symbolic,)]))
    if "SKIPPED" in outs[0]:
        return "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
    for out in outs:
        assert "The program is SAFE on this entry point" in out and "0 errors, 0 unproven" in out, out
    line = next(ln for ln in outs[1].splitlines() if "The program is SAFE" in ln)
    return f"concrete + symbolic {line.split(':', 1)[1].strip()}"


# (name, target, replacement)
FAULTS = [
    ("self_check_accepts_duplicate_ids", "if ((ids[res] & ID_DEFINED) != 0u8) { fail EShdIrInvalid; }", ""),
    ("unsanitized_division_accepted", "if ((ins.flags & IR_FLAG_DIV_SANITIZED) != 0u32) { pass NIL; }", "pass NIL;"),
    ("interface_misses_callees", "if (seen[c => int64] == 0i32) {", "if (false) {"),
    ("stale_local_read", "&& (em.vals[xv.root.id => int64].epoch == em.local_epoch[ri.imm_i32 => int64]));", ");"),
    ("discard_returns", "bp.demote_to[u] = here;", ""),
    ("bool_kept_in_blocks", "ScalarKind:sk = is ((v != TV_LOGICAL) && (t.scalar == ScalarKind.Bool)) : ScalarKind.U32 : t.scalar;",
     "ScalarKind:sk = t.scalar;"),
]


def build_o0(program: Path, out: Path, optimized: bool = False) -> Path:
    """What scripts/build.sh does without the proof obligations, which a planted fault does not need: OUT/m, and with
    `optimized` OUT/m.O2 as well."""
    with (ROOT / "nitpick.toml").open("rb") as f:
        chain = tomllib.load(f)["toolchain"]
    env = {**os.environ, "PATH": f"{os.environ.get('LLVM_BIN', '/usr/lib/llvm-20/bin')}:{os.environ['PATH']}:{Path.home()}/.local/bin"}
    npkc = shutil.which(os.environ.get("NPKC") or "npkc", path=env["PATH"])
    assert npkc, "npkc not found (set NPKC)"
    runtime = Path(os.environ.get("NPKRT") or Path.home() / ".local/lib/nitpick/npkrt.o")
    if not runtime.is_file():
        runtime = Path(npkc).with_name("npkrt.o")
    out.mkdir()
    ll, obj, exe = out / "m.ll", out / "m.o", out / "m"
    commands = [[npkc, "--extra-picky=no-wildx", program, "-o", ll],
                ["llc", *chain["llc-flags"], ll, "-o", obj], ["ld.lld", *chain["lld-flags"], "-o", exe, obj, runtime]]
    if optimized:
        o2, o2_obj = out / "m.O2.ll", out / "m.O2.o"
        commands += [["opt", *chain["opt-flags"], ll, "-o", o2], ["llc", *chain["llc-opt-flags"], o2, "-o", o2_obj],
                     ["ld.lld", *chain["lld-flags"], "-o", out / "m.O2", o2_obj, runtime]]
    for cmd in commands:
        r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, env=env, check=False)
        assert r.returncode == 0, f"{cmd[0]} failed on {program}:\n{r.stdout}\n{r.stderr}"
    return exe


def caught(item: tuple[str, str, str], work: Path) -> str:
    name, target, repl = item
    sources = {f: f.read_text(encoding="utf-8") for f in (EMITTER, BLOCK_ORDER)}
    assert sum(t.count(target) for t in sources.values()) == 1, f"planted fault {name}: its target is not unique in the emitter"
    file, source = next((f, t) for f, t in sources.items() if target in t)
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp11_emit_spirv").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp11_emit_spirv")
    (copy / file.relative_to(ROOT)).write_text(source.replace(target, repl), encoding="utf-8")
    exe = build_o0(copy / "tests/wp11_emit_spirv/wp11_emit_spirv.npk", copy / "bin")
    try:
        check_rules(emit(exe, copy / "out"))
    except AssertionError as why:
        return f"{name}: {why}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    update = sys.argv[1:] == ["--update-golden"]
    assert update or not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp11-") as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        work = Path(tmp)
        faults = [] if update else [pool.submit(caught, f, work) for f in FAULTS]
        built = subprocess.run([str(BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        modules = emit(Path(f"{prefix}.O0"), work / "o0")
        assert emit(Path(f"{prefix}.O2"), work / "o2") == modules, "-O0 and -O2 write different modules"
        check_rules(modules)
        if update:
            GOLDEN.mkdir(parents=True, exist_ok=True)
            for p in GOLDEN.glob("*.spv"):
                p.unlink()
            for name, data in golden_files(modules).items():
                (GOLDEN / name).write_bytes(data)
        n_golden = check_goldens(modules)
        val_note = spirv_val(work / "o0", list(modules))
        n_fns = check_ir(Path(f"{prefix}.ll"))
        nikos_note = check_nikos(Path(f"{prefix}.ll"))
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP11_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-11 PASS (PORT-SHD-06, AT-SHD-12): {len(modules)} SPIR-V 1.6 modules ({len(CORPUS)} corpus and stdlib + {len(list(CASES.glob('*.npksl')))} feature "
        f"shaders, scalar and std layout, @gui_fragment vertex), {n_golden} goldens equal, section 2.4 rules hold, {val_note}, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(messages)}/{len(FAULTS)} planted faults caught, {nikos_note}"
    )


if __name__ == "__main__":
    main()
