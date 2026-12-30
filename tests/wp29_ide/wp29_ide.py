#!/usr/bin/env python3
"""WP-SHD-29 (PORT-SHD-11, AT-SHD-04): verifies src/api_cli/{shader_analysis,ide_lsp_diagnostics}.npk and
src/sema_safety/entry_interface.npk.

  - `check_npksl_diagnostics` gives the list a full compile gives, message for message and place for place, for every
    source of the corpus, of src/api_cli/stdlib_ui and of the feature cases, and for each of the programs of
    tests/wp17_fuzz/language_rules.txt that break one rule of the language, for three sets of targets. Whatever passes
    the analysis is then written by every back end without a word.
  - One mistake is one message: each of those programs gives exactly one, and in cases/*.npksl, which make many mistakes
    in one module, each line gives the messages after its `//~`, in order, and nothing else is said.
  - Every message stands at a place in the text, inside its line.
  - -O0 and -O2 agree; no float, indirect call or recursion in the IR; four planted faults are caught."""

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
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "tests/wp29_ide/wp29_ide.npk"
CASES = sorted((ROOT / "tests/wp29_ide/cases").glob("*.npksl"))
RULES = ROOT / "tests/wp17_fuzz/language_rules.txt"
VALID = [*emitter.CORPUS, *sorted(ROOT.glob("tests/wp1*/cases/*.npksl"))]
# SPIR-V and host module; CPU kernel alone; all three.
TARGETS = (5, 8, 13)

Message = tuple[str, int, int, int, int, int, str]      # severity, code, line, column, start, stop, text


def rules(out: Path) -> list[tuple[str, Path]]:
    found = []
    for k, (head, body) in enumerate(re.findall(r"^//! ([^\n]*)\n(.*?)(?=^//! |\Z)", RULES.read_text(), re.M | re.S)):
        path = out / f"rule{k}.npksl"
        path.write_text(body.strip() + "\n")
        found.append((head.strip(), path))
    return found


def lists(binary: Path, mode: str, targets: int, files: list[Path], out: Path) -> dict[Path, list[Message]]:
    report = out / f"{mode}.{targets}.txt"
    r = subprocess.run([str(binary), mode, str(targets), str(report), *map(str, files)], check=False)
    assert r.returncode == 0, f"{mode} {targets} exited {r.returncode} (4, 5: a back end refuses what the analysis passed)"
    got: dict[Path, list[Message]] = {}
    for row in report.read_text().splitlines():
        if row.startswith("file "):
            current = got.setdefault(Path(row[5:]), [])
        else:
            severity, *numbers, text = row.split(" ", 6)
            current.append((severity, *map(int, numbers), text))
    assert list(got) == files
    return got


def check_places(got: dict[Path, list[Message]]) -> int:
    count = 0
    for path, messages in got.items():
        data = path.read_bytes()
        starts = [0, *(m.end() for m in re.finditer(rb"\n", data))]
        for severity, _, line, column, start, stop, text in messages:
            count += 1
            if line == 0:
                assert (column, start, stop) == (0, 0, 0), f"{path.name}: {text}"
                continue
            assert starts[line - 1] <= start < stop <= len(data), f"{path.name}:{line}: {text} at {start}..{stop}"
            assert len(data[starts[line - 1]:start].decode()) == column - 1, f"{path.name}:{line}:{column}: {text} starts at byte {start}"
        assert [m[2:4] for m in messages] == sorted(m[2:4] for m in messages), f"{path.name}: not in the order of the text"
    return count


def check_all(binary: Path, out: Path) -> tuple[int, int]:
    out.mkdir()
    broken = rules(out)
    files = [p for _, p in broken] + VALID + CASES
    count = 0
    for targets in TARGETS:
        got = lists(binary, "check", targets, files, out)
        full = lists(binary, "full", targets, files, out)
        for path in files:
            assert got[path] == full[path], f"{path.name}, targets {targets}: the check says {got[path]}, the compiler {full[path]}"
        count += check_places(got)
        if targets == TARGETS[0]:
            for head, path in broken:
                said = [f"{m[2]} {m[6]}" for m in got[path]] or ["ok"]
                assert said == [head], f"{path.read_text()}expected: {head}\ngot:      {said}"
            for path in VALID:
                assert not got[path], f"{path.name}: {got[path][0]}"
            for path in CASES:
                want = [(no, note.strip()) for no, row in enumerate(path.read_text().splitlines(), 1) if "//~" in row for note in row.split("//~", 1)[1].split("|")]
                said = [(m[2], m[6]) for m in got[path]]
                assert said == want, f"{path.name}:\n  too much: {[m for m in said if m not in want]}\n  missing:  {[m for m in want if m not in said]}"
    return len(files), count


# (name, file, target, replacement)
FAULTS = [
    ("faulty_names_reported", "sema_safety/typechecker.npk", "        if (string_equals(tc.faulty[i], name)) { pass true; }", ""),
    ("layout_not_asked", "api_cli/shader_analysis.npk", "if (raw has_target(opts, TARGET_NPK_REFL | TARGET_NPK_CPU_SIMD)) {", "if (false) {"),
    ("kernel_not_tried", "api_cli/shader_analysis.npk", "(raw reads_globals(@sh.ir)) || (!(raw has_gui_entry(@sh.ir)))", "false"),
    ("place_forgotten", "contracts/ast_types.npk", "        byte_off: span.byte_off,\n        span_len", "        byte_off: 0i32,\n        span_len"),
]


def caught(item: tuple[str, str, str, str], work: Path) -> str:
    name, file, target, repl = item
    source = (ROOT / "src" / file).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {file}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp29_ide").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp29_ide")
    (copy / "src" / file).write_text(source.replace(target, repl), encoding="utf-8")
    binary = emitter.build_o0(copy / "tests/wp29_ide" / PROG.name, copy / "bin")
    try:
        check_all(binary, copy / "out")
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp29-") as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        work = Path(tmp)
        faults = [pool.submit(caught, f, work) for f in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        for level in ("O0", "O2"):
            code = subprocess.run([f"{prefix}.{level}"], check=False).returncode
            assert code == 0, f"{level}: unit test {code}"
        n_files, n_messages = check_all(Path(f"{prefix}.O2"), work / "o2")
        assert check_all(Path(f"{prefix}.O0"), work / "o0") == (n_files, n_messages)
        for t in TARGETS:
            a, b = ((work / f"{level}/check.{t}.txt").read_text().replace(f"/{level}/", "/") for level in ("o0", "o2"))
            assert a == b, "-O0 and -O2 say different things"
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("shader_analysis", "ide_lsp_diagnostics", "entry_interface"), 15)
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP29_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-29 PASS (PORT-SHD-11, AT-SHD-04): the check and the compiler say the same about {n_files} sources for {len(TARGETS)} sets of targets "
        f"({n_messages} messages, each at its place), one message per mistake in {len(rules_count())} rule programs and {len(CASES)} sources with many, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(messages)}/{len(FAULTS)} planted faults caught"
    )


def rules_count() -> list[str]:
    return re.findall(r"^//! ", RULES.read_text(), re.M)


if __name__ == "__main__":
    main()
