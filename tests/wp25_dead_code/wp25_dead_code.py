#!/usr/bin/env python3
"""WP-SHD-25 (AT-SHD-12): verifies src/sema_safety/dead_binding_elim.npk.

  - The program's unit tests: what goes (values, variables, functions and blocks nothing needs) and what stays (every
    declared binding, and all a shader does to the outside).
  - For every shader of the corpus, of src/api_cli/stdlib_ui, of the feature cases of WP-SHD-11 and WP-SHD-15 and of the
    48 random ones of WP-SHD-17: the host module is the same before and after, the IR passes the verifier, and pruning
    it again finds nothing.
  - Pruned CPU kernels draw the pixels the others draw, bit for bit.
  - Pruned modules as SPIR-V follow the emitter's rules, list the same variables in every OpEntryPoint, are never longer
    than the goldens, and are valid where spirv-val is installed. The emitter writes only what is needed anyway: most
    modules of the corpus are word for word the same.
  - -O0 and -O2 agree; no float, indirect call or recursion in the IR; six planted faults are caught without spirv-val."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
for folder in ("wp11_emit_spirv", "wp15_cpu_kernel", "wp16_stdlib_ui", "wp24_const_fold"):
    sys.path.insert(0, str(ROOT / "tests" / folder))
import spirv_rules  # noqa: E402
import wp11_emit_spirv as emitter  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
import wp16_stdlib_ui as stdlib  # noqa: E402
import wp24_const_fold as folder_tests  # noqa: E402

PROG = ROOT / "tests/wp25_dead_code/wp25_dead_code.npk"
PASS = ROOT / "src/sema_safety/dead_binding_elim.npk"


def check_kernels(ways: list[tuple[str, Path]], work: Path) -> tuple[int, dict[str, str]]:
    """Kernels of the first program and of the others draw the same. Returns the images, and the texts of the last."""
    work.mkdir()
    rand, rand_jobs = folder_tests.random_shaders(work / "random")
    sources = [*kernels.SOURCES, *sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl")), *rand]
    drawn: list[dict[str, bytes]] = []
    for way, program in ways:
        texts = kernels.generate(program, work / way, sources)
        kernels.check_text(texts)
        table = [*kernels.KERNELS, *stdlib.KERNELS, *((s.stem, kernels.entry_points(texts[f"{s.stem}_cpu_fb"])[0], "X", [[]]) for s in rand)]
        runner = emitter.build_o0(kernels.host_program(work / way, texts, table), work / f"{way}_runner")
        first = len(kernels.KERNELS)
        jobs = kernels.all_jobs(texts)
        jobs += [(f"{n}.{k}", first + at, 49, 27, 0.75, kernels.words(values)) for at, (n, _, _, sets) in enumerate(stdlib.KERNELS) for k, values in enumerate(sets)]
        first += len(stdlib.KERNELS)
        jobs += [(name, first + rand.index(source), 49, 27, time, params) for name, source, time, params in rand_jobs]
        drawn.append(kernels.render(runner, work / f"{way}_images", jobs))
    different = [n for images in drawn[1:] for n in images if images[n] != drawn[0][n]]
    assert not different, f"pruning changes the pixels of {len(different)} images: {different[:5]}"
    return len(drawn[0]), texts


def check_spirv(binary: Path, work: Path) -> tuple[int, int]:
    """Modules, and those equal to the golden."""
    work.mkdir()
    rand, _ = folder_tests.random_shaders(work / "random")
    sources = [*emitter.CORPUS, *sorted(emitter.CASES.glob("*.npksl")), *rand]
    r = subprocess.run([str(binary), "spv", *(str(x) for s in sources for x in (s, work / f"{s.stem}.spv"))], check=False)
    assert r.returncode == 0, f"spv exited {r.returncode} (222: the host module changes, 223: the IR is broken or pruning twice finds more)"
    same = 0
    for s in sources:
        data = (work / f"{s.stem}.spv").read_bytes()
        facts = spirv_rules.check_module(data, "scalar", s.stem)
        golden = emitter.GOLDEN / f"{s.stem}.spv"
        if golden.is_file():
            was = golden.read_bytes()
            before = spirv_rules.check_module(was, "scalar", s.stem)
            lists = [{e: sorted(f.storage[v] for v in ids) for e, ids in f.interfaces.items()} for f in (before, facts)]
            assert lists[0] == lists[1] and len(data) <= len(was), f"{s.stem}: interface or length differ from the golden"
            same += data == was
    return len(sources), same


# (name, target, replacement)
FAULTS = [
    ("calls_always_pure", "if (effect && (!pr.fn_effect[fi])) {", "if (false) {"),
    ("stores_forgotten", "            drop need(pr, IrInstId{ id: s });\n", ""),
    ("indices_forgotten", "drop need(pr, ir.index_steps[es +% k].dyn_idx);", "drop need(pr, NO_IR_INST);"),
    ("binding_removed", "    ir.funcs = move(funcs);\n", "    if (ir.globals.count > 1i64) { discard(raw list_pop(@ir.globals)); }\n    ir.funcs = move(funcs);\n"),
    ("discard_is_nothing", "|| (blk.term_kind == IrTermKind.TermDiscard)", ""),
    ("first_case_twice", "IrSwitchCase:c = ir.switch_cases[cs +% k];", "IrSwitchCase:c = ir.switch_cases[cs];"),
]


def caught(item: tuple[str, str, str], driver: Path, work: Path) -> str:
    name, target, repl = item
    source = PASS.read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests/wp25_dead_code").mkdir(parents=True)
    shutil.copy2(PROG, copy / "tests/wp25_dead_code")
    (copy / PASS.relative_to(ROOT)).write_text(source.replace(target, repl), encoding="utf-8")
    binary = emitter.build_o0(copy / "tests/wp25_dead_code" / PROG.name, copy / "bin")
    try:
        code = subprocess.run([str(binary)], check=False).returncode
        assert code == 0, f"unit test {code}"
        check_spirv(binary, copy / "spirv")
        check_kernels([("plain", driver), ("pruned", binary)], copy / "kernels")
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp25-") as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        work = Path(tmp)
        driver = emitter.build_o0(kernels.PROG, work / "driver")
        faults = [pool.submit(caught, f, driver, work) for f in FAULTS]
        prefix = kernels.build(PROG, work / "bin")
        o0, o2 = Path(f"{prefix}.O0"), Path(f"{prefix}.O2")
        for binary in (o0, o2):
            code = subprocess.run([str(binary)], check=False).returncode
            assert code == 0, f"{binary.name}: unit test {code}"
        slow = pool.submit(check_spirv, o0, work / "spirv_o0")
        n_images, texts = check_kernels([("plain", driver), ("pruned", o2)], work / "kernels")
        n_spirv, n_same = check_spirv(o2, work / "spirv_o2")
        assert slow.result() == (n_spirv, n_same)
        assert all((work / "spirv_o0" / p.name).read_bytes() == p.read_bytes() for p in (work / "spirv_o2").glob("*.spv")), "-O0 and -O2 prune differently"
        assert kernels.generate(o0, work / "kernels_o0", [*kernels.SOURCES]).items() <= texts.items(), "-O0 and -O2 write different kernels"
        val_note = folder_tests.spirv_val(work / "spirv_o2")
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("dead_binding_elim", "block_order"), 12)
        messages = [f.result() for f in faults]
    if "-v" in os.environ.get("WP25_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-25 PASS (AT-SHD-12): {n_spirv} shaders pruned with the host module unchanged, their SPIR-V follows the rules ({n_same} of {len(emitter.CORPUS)} "
        f"corpus modules equal the goldens, none is longer), {val_note}, {n_images} images of pruned CPU kernels equal the others, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(messages)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
