#!/usr/bin/env python3
"""WP-SHD-21, Tier 0 half (AT-SHD-11, AT-SHD-16): struct layouts under `scalar`, `std430` and `std140`.

  - tests/test_layout_cross_api.npk, at -O0 and -O2: tables written by hand from the Vulkan specification.
  - Random structs of every member type, nested and in arrays, against the rules written down a second time here.
  - The host modules of the random structs compile with npkc --extra-picky=no-wildx and hold: `assert_static` on the size
    of every struct.
  - Planted faults in the solver are caught by the tables.

The members' values make the round trip through a GPU in tests/test_layout_lavapipe_roundtrip.npk, once `npkvulkan`
exists. That the SPIR-V has the same offsets as the host modules is in tests/wp14_npk_reflection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "tests/test_layout_cross_api.npk"
RANDOM = 400
COMPILED = 24


def up(value: int, to: int) -> int:
    return (value + to - 1) // to * to


# A type: ("scalar",), ("vec", n), ("mat", columns, rows), ("array", element, count), ("struct", name, members)
def layout(t: tuple, rule: str) -> tuple[int, int, str]:
    """Alignment, size, and what the text says behind the offset of such a member."""
    if t[0] == "scalar":
        return 4, 4, ""
    if t[0] == "vec":
        return (4 if rule == "scalar" else {2: 8, 3: 16, 4: 16}[t[1]]), 4 * t[1], ""
    if t[0] == "mat":                                   # an array of its columns
        align, size, _ = layout(("array", ("vec", t[2]), t[1]), rule)
        return align, size, f"|{size // t[1]}"
    if t[0] == "array":
        align, size, _ = layout(t[1], rule)
        align = up(align, 16) if rule == "std140" else align
        return align, up(size, align) * t[2], f"/{up(size, align)}"
    align = max(layout(m, rule)[0] for m in t[2])
    align = up(align, 16) if rule == "std140" else align
    return align, up(offsets(t, rule)[1], align), ""


def offsets(t: tuple, rule: str) -> tuple[list[str], int]:
    at, text = 0, []
    for m in t[2]:
        align, size, note = layout(m, rule)
        at = up(at, align)
        text.append(f"{at}{note}")
        at += size
    return text, at


def show(t: tuple, rule: str) -> str:
    return " ".join(offsets(t, rule)[0]) + f" ={layout(t, rule)[1]}"


class Maker:
    def __init__(self, seed: int) -> None:
        self.rnd, self.decls = random.Random(seed), []

    def member(self, depth: int) -> tuple[tuple, str]:
        """A type and how it is written."""
        r, kind = self.rnd, self.rnd.choice(["f32", "i32", "u32", "bool"])
        what = r.choice(["scalar", "scalar", "vec", "vec", "vec", "mat", "array", "array", "struct"])
        if what == "struct" and depth < 3:
            return self.struct(f"T{len(self.decls)}", depth + 1)
        if what == "array" and depth < 4:
            elem, text = self.member(depth + 1)
            count = r.choice([1, 2, 3, 5, 700])
            return ("array", elem, count), f"array<{text}, {count}>"
        if what == "mat":
            c, n = r.randint(2, 4), r.randint(2, 4)
            return ("mat", c, n), f"mat{c}x{n}<f32>"
        if what == "vec":
            n = r.randint(2, 4)
            return ("vec", n), f"vec{n}<{kind}>"
        return ("scalar",), kind

    def struct(self, name: str, depth: int) -> tuple[tuple, str]:
        members = [self.member(depth) for _ in range(self.rnd.randint(1, 6))]
        name = f"{name}_{len(self.decls)}"
        self.decls.append(f"struct {name} {{ " + " ".join(f"m{k}: {text}," for k, (_, text) in enumerate(members)) + " };")
        return ("struct", name, [t for t, _ in members]), name


def random_structs(work: Path) -> list[tuple[Path, tuple]]:
    work.mkdir()
    made = []
    for seed in range(RANDOM):
        maker = Maker(seed)
        t, name = maker.struct("S", 0)
        if layout(t, "std140")[1] > 1 << 24:
            continue
        path = work / f"s{seed}.npksl"
        path.write_text("\n".join(maker.decls) + f"\n@group(0) @binding(0) var<uniform> u: {name};\n@group(0) @binding(1) var<storage, read> s: {name};\n"
                        "@compute @workgroup_size(1) fn cs() { }\n")
        made.append((path, t))
    return made


def check_random(binary: Path, made: list[tuple[Path, tuple]], out: Path) -> int:
    out.mkdir()
    code = subprocess.run([str(binary), str(out), *(str(p) for p, _ in made)], check=False).returncode
    assert code == 0, f"{binary.name}: exit {code} (10 to 29: a table row in scalar, 30 to 49: in std, 60: a random struct does not compile)"
    for path, t in made:
        want = [show(t, "scalar"), show(t, "std140") + "; " + show(t, "std430")]
        got = (out / f"{path.stem}.txt").read_text().splitlines()
        assert got == want, f"{path.read_text()}expected: {want}\ngot:      {got}"
    return len(made) * 3


def check_host_modules(out: Path, made: list[tuple[Path, tuple]], work: Path) -> int:
    """One program that uses the layout checks of all of them, so that the compiler evaluates each `assert_static`."""
    work.mkdir()
    names = [f"{p.stem}_{how}_refl" for p, _ in made[:COMPILED] for how in ("scalar", "std")]
    for n in names:
        shutil.copy2(out / f"{n}.npk", work)
    failsafe = PROG.read_text()
    failsafe = re.sub(r"        \(EShd.*\n", "", failsafe[failsafe.index("func:failsafe"):])
    source = "mod:holds;\n" + "".join(f'use "./{n}.npk".{{{n}_layout_holds}};\n' for n in names)
    source += "func:main = int32(cstring[]:argv) {\n" + "".join(f"    discard(raw {n}_layout_holds());\n" for n in names) + "    exit 0i32;\n};\n\n" + failsafe
    (work / "holds.npk").write_text(source)
    binary = emitter.build_o0(work / "holds.npk", work / "bin")
    assert subprocess.run([str(binary)], check=False).returncode == 0
    return len(names)


# (name, target in src/sema_safety/layout_solver.npk, replacement)
FAULTS = [
    ("std140_arrays_like_std430", "(mode == LayoutMode.Std140) : (raw align_up_bytes(elem_align, 16i64)) : elem_align;", "(false) : 0i64 : elem_align;"),
    ("std140_matrices_like_std430", "    if (mode == LayoutMode.Std140) {\n        // std140 rounds matrix", "    if (false) {\n        // std140 rounds matrix"),
    ("vec3_of_16_bytes", "    int64:byte_sz = n * 4i64;\n", "    int64:byte_sz = (is ((n == 3i64) && (layout_mode != LAYOUT_SCALAR_VK14)) : 4i64 : n) * 4i64;\n"),
    ("push_constants_in_std140", "if (space == AddressSpace.Uniform) { pass LayoutMode.Std140; }", "if (space != AddressSpace.StorageRead) { pass LayoutMode.Std140; }"),
]


def caught(item: tuple[str, str, str], work: Path) -> str:
    name, target, repl = item
    path = "src/sema_safety/layout_solver.npk"
    source = (ROOT / path).read_text(encoding="utf-8")
    assert source.count(target) == 1, f"planted fault {name}: its target is not unique in {path}"
    copy = work / name
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "tests").mkdir()
    shutil.copy2(PROG, copy / "tests")
    (copy / path).write_text(source.replace(target, repl), encoding="utf-8")
    code = subprocess.run([str(emitter.build_o0(copy / "tests" / PROG.name, copy / "bin"))], check=False).returncode
    assert 10 <= code <= 51, f"planted fault {name}: exit {code}"
    return name


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp21-") as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        work = Path(tmp)
        faults = [pool.submit(caught, item, work) for item in FAULTS]
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        made = random_structs(work / "random")
        n_random = [check_random(Path(f"{prefix}.{level}"), made, work / level) for level in ("O0", "O2")][0]
        n_modules = check_host_modules(work / "O2", made, work / "host")
        names = [f.result() for f in faults]
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("test_layout_cross_api",), 5)
    print(
        f"WP-SHD-21 Tier 0 PASS (AT-SHD-11, AT-SHD-16): 15 structs and the push constants equal the tables written by hand from the specification, "
        f"{n_random} layouts of {len(made)} random structs equal a second calculation, {n_modules} host modules compile and hold, "
        f"{n_fns} IR funcs with 0 floats/indirect/recursion, -O0 == -O2, {len(names)}/{len(FAULTS)} planted faults caught"
    )


if __name__ == "__main__":
    main()
