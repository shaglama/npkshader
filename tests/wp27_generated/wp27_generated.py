#!/usr/bin/env python3
"""WP-SHD-27 (AT-SHD-17, AT-SHD-24): the modules the compiler generates, and q16_rt.npk, under NIKOS.

For each of the 40 shaders of the corpus and src/api_cli/stdlib_ui, and for the kernels of tests/wp15_cpu_kernel that
use every operation there is, npkshaderc writes NAME_spv.npk, NAME_refl.npk and NAME_cpu_fb.npk. A harness that takes
everything the host decides as an argument (the tile, the target, the clock, the parameters, the host struct) uses all
of them:

  - It compiles with npkc --extra-picky=no-wildx.
  - scripts/verify_nikos.sh finds no error and leaves nothing unproven, for every value of these arguments.
  - Every trap of Nitpick's in a kernel is proven to be out of reach, but for the measures of loops (4119), which the
    analysis is not exact enough for. No index, no sum, no division and no shift can trap, whatever the input.
  - The text of a kernel has no operator that could trap, and its IR no float, indirect call or recursion.

The same for the four-lane functions of q16_rt.npk, whose scalar twins WP-SHD-33 proves. Planted faults in the runtime are
caught. Without NIKOS, only the compiler and the scan run, and that is said."""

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
sys.path[:0] = [str(ROOT / f"tests/{d}") for d in ("wp11_emit_spirv", "wp15_cpu_kernel")]
import wp11_emit_spirv as emitter  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402

CLI = ROOT / "src/api_cli/npkshaderc_main.npk"
VERIFY = ROOT / "scripts/verify_nikos.sh"
RUNTIME = ROOT / "src/rt/q16_rt.npk"
KERNEL_CASES = sorted((ROOT / "tests/wp15_cpu_kernel/cases").glob("k*.npksl"))
TILE = "int32:x0, int32:y0, int32:w, int32:h, int32:rect_w, int32:rect_h, int32:time"
JOBS = min(4, os.cpu_count() or 1)


def failsafe() -> str:
    text = kernels.PROG.read_text()
    text = re.sub(r"        \(EShd.*\n", "", text[text.index("func:failsafe"):])
    return text.replace("        (*) ", "        (EShdKernelSpan)    { exit 6i32; },\n        (*) ")


def write(program: Path, uses: list[str], params: list[str], body: list[str]) -> Path:
    program.write_text(f"""mod:{program.stem};
use "./q16_rt.npk".*;
{chr(10).join(uses)}
pub func:nikos_proof_harness = int32({", ".join([TILE, *params])}) never fails {{
    uint8[96]:dst = [{", ".join(["0u8"] * 96)}];
{chr(10).join("    " + line for line in body)}
    pass 0i32;
}};
func:main = int32(cstring[]:argv) {{ exit 0i32; }};

{failsafe()}""")
    return program


def host_harness(out: Path, name: str, stems: list[str]) -> Path:
    """The constants and host modules of some shaders. Structs are arguments, so nothing is known about any word of them."""
    uses, params, body = [], [], []
    for stem in stems:
        spv, refl = ((out / f"{stem}_{kind}.npk").read_text() for kind in ("spv", "refl"))
        words = re.findall(r"^pub fixed uint32\[(\d+)\]:(\w+) = \[", spv, re.M)
        names = re.findall(r"^pub func:(\w+_layout_holds) =", refl, re.M)
        for count, n in words:                          # any place in it, and another for each
            at = f"i{len(params)}"
            params.append(f"int32:{at}")
            body.append(f"if (({at} >= 0i32) && ({at} < {count}i32)) {{ discard({n}[{at} => int64]); }}")
        body += [f"if (!(raw {n}())) {{ pass 2i32; }}" for n in names]
        for m in re.finditer(r"^pub func:(\w+_params_to_q16) = \w+\((\w+):p\)", refl, re.M):
            names += [m[1], m[2]]
            body.append(f"discard(raw {m[1]}(host{len(params)}));")
            params.append(f"{m[2]}:host{len(params)}")
        uses += [f'use "./{stem}_spv.npk".{{{", ".join(n for _, n in words)}}};', f'use "./{stem}_refl.npk".{{{", ".join(dict.fromkeys(names))}}};']
    return write(out / f"{name}.npk", uses, params, body)


def kernel_harness(out: Path, stem: str) -> Path:
    kernel, refl = ((out / f"{stem}_{kind}.npk").read_text() for kind in ("cpu_fb", "refl"))
    blocks = dict(re.findall(r"^pub func:(\w+)_params_to_q16 = (\w+)\(", refl, re.M))
    entries, params, body = kernels.entry_points(kernel), [], []
    uses = [f'use "./{stem}_cpu_fb.npk".{{{", ".join(f"eval_{e}_tile_q16" for e in entries)}}};']
    if blocks:
        uses.append(f'use "./{stem}_refl.npk".{{{", ".join(dict.fromkeys(blocks.values()))}}};')
    for k, e in enumerate(entries):
        params += [f"{blocks[e]}:block{k}"] if e in blocks else []
        body.append(f"Result<NIL>:drawn{k} = eval_{e}_tile_q16(dst[0i64...96i64], 48i64, x0, y0, w, h, rect_w, rect_h, time{f', block{k}' if e in blocks else ''});")
        body.append(f"if (drawn{k}.is_error) {{ pass 3i32; }}")
    return write(out / f"kernel_{stem}.npk", uses, params, body)


def runtime_harness(out: Path) -> Path:
    """Every four-lane function of the runtime, on lanes nothing is known about."""
    params = [f"int32:{v}{k}" for v in "abcd" for k in range(4)] + [f"flt32:f{k}" for k in range(4)]
    body = [f"simd<int32, 4>:{v} = simd({v}0, {v}1, {v}2, {v}3);" for v in "abcd"] + ["simd<flt32, 4>:f = simd(f0, f1, f2, f3);"]
    body += ["int32[24]:words = [" + ", ".join(f"{'abcd'[k % 4]}{k // 6}" for k in range(24)) + "];",
             "simd<int32, 4>[8]:cells = [a, b, c, d, a, b, c, d];", "simd<int32, 4>[8]:parts = [d, c, b, a, d, c, b, a];"]
    found = re.findall(r"^pub func:(\w+_x4) = [^(]+\(([^)]*)\)", RUNTIME.read_text(), re.M | re.S)
    for name, takes in found:
        kinds = [t.split(":")[0].strip() for t in re.split(r",(?![^<]*>)", takes) if t.strip()]
        lanes, args = iter("abcd" * 3), []
        for kind in kinds:
            args.append({"simd<int32, 4>": lambda: next(lanes), "simd<flt32, 4>": lambda: "f", "simd<int64, 4>": lambda: f"({next(lanes)} => simd<int64, 4>)", "simd<bool, 4>": lambda: f"({next(lanes)} > {next(lanes)})", "int32": lambda: "x0", "int64": lambda: "(w => int64)",
                         "uint8[]": lambda: "dst[0i64...96i64]", "int32[]": lambda: "words[0i64...24i64]", "fixed int32[]": lambda: "words[0i64...24i64]",
                         "simd<int32, 4>[]": lambda: "cells[0i64...8i64]", "fixed simd<int32, 4>[]": lambda: "parts[0i64...8i64]"}[kind]())
        body.append(f"drop {name}({', '.join(args)});" if re.search(rf"^pub func:{name} = NIL", RUNTIME.read_text(), re.M) else f"discard(raw {name}({', '.join(args)}));")
    return write(out / "runtime.npk", [], params, body)


def compile_only(program: Path) -> Path:
    r = subprocess.run([str(emitter.BUILD_SH), "--ir-only", "-o", str(program.parent / "ir" / program.stem), str(program)], text=True, capture_output=True, check=False)
    assert r.returncode == 0, f"{program.name}:\n{r.stdout}\n{r.stderr}"
    return Path(r.stdout.strip() + ".ll")


def verify(ll: Path) -> tuple[int, int, int]:
    """Checks, traps and those of the traps that are proven to be out of reach. NIKOS does not follow floating point, so a
    conversion of the host's `flt32` (4117), behind two comparisons in q16_from_f32_clamped, stays open."""
    r = subprocess.run([str(VERIFY), "--domains", "interval", "--traps", "4119" if ll.stem.startswith("kernel") else "4119,4117", str(ll)], text=True, capture_output=True, check=False)
    text = r.stdout + r.stderr
    assert r.returncode == 0, f"{ll.stem}: {text}"
    safe, dead = re.search(r"The program is SAFE on this entry point: (\d+) checks", text), re.search(r"(\d+) of (\d+) traps are out of reach", text)
    assert safe and dead, f"{ll.stem}: {text}"
    return int(safe[1]), int(dead[2]), int(dead[1])


def generate(cli: Path, out: Path, sources: list[Path]) -> None:
    out.mkdir()
    shutil.copy2(RUNTIME, out)
    gui = [s for s in sources if "@gui_fragment" in s.read_text()]
    for targets, files in (("npk-spv,npk-refl", [s for s in sources if s not in gui]), ("npk-spv,npk-refl,npk-cpu-simd", gui)):
        r = subprocess.run([str(cli), f"--target={targets}", "-o", str(out), *map(str, files)], text=True, capture_output=True, check=False)
        assert r.returncode == 0, r.stderr


# (name, what is left out of q16_rt.npk, its replacement): npkc puts a trap there, which NIKOS then cannot exclude.
FAULTS = [
    ("pixel_unguarded", "    if ((at >= 0i64) && (at < dst.len)) { dst[at] = (v & 255i32) =>! uint8; }", "    dst[at] = (v & 255i32) =>! uint8;"),
    ("table_index_unmasked", "    int64:i0 = idx[0i64] & 255i64;\n    int64:i1 = idx[1i64] & 255i64;\n    int64:i2 = idx[2i64] & 255i64;\n    int64:i3 = idx[3i64] & 255i64;\n\n    simd<int64, 4>:y0 = simd(EXP2_LUT",
     "    int64:i0 = xc[0i64] >> 22i64;\n    int64:i1 = idx[1i64] & 255i64;\n    int64:i2 = idx[2i64] & 255i64;\n    int64:i3 = idx[3i64] & 255i64;\n\n    simd<int64, 4>:y0 = simd(EXP2_LUT"),
    ("shift_unmasked", "    simd<int64, 4>:half = simd(1i64) << ((rsh -% simd(1i64)) & simd(63i64));\n    simd<int64, 4>:v_right",
     "    simd<int64, 4>:half = simd(1i64) << (neg_sh -% simd(1i64));\n    simd<int64, 4>:v_right"),
]


def caught(item: tuple[str, str, str], out: Path, work: Path) -> str:
    name, target, repl = item
    text = RUNTIME.read_text()
    assert text.count(target) == 1, f"planted fault {name}: its target is not unique in q16_rt.npk"
    copy = work / name
    copy.mkdir()
    (copy / "q16_rt.npk").write_text(text.replace(target, repl))
    shutil.copy2(out / "runtime.npk", copy)
    try:
        verify(compile_only(copy / "runtime.npk"))
    except AssertionError as why:
        assert "not proven to be out of reach" in str(why) or "unproven places" in str(why), f"planted fault {name}: {why}"
        return name
    raise RuntimeError(f"planted fault {name} was not caught")


def main() -> None:
    assert not sys.argv[1:], __doc__
    nikos = bool(shutil.which(os.environ.get("IKOS_PP", "ikos-pp")) and shutil.which(os.environ.get("IKOS_ANALYZER", "ikos-analyzer")))
    assert nikos or os.environ.get("NPKSHADER_ALLOW_NO_NIKOS") == "1", "ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 to do without)"
    with tempfile.TemporaryDirectory(prefix="npkshader-wp27-") as tmp, ThreadPoolExecutor(max_workers=JOBS) as pool:
        work = Path(tmp)
        out = work / "generated"
        sources = [*emitter.CORPUS, *KERNEL_CASES]
        generate(emitter.build_o0(CLI, work / "cli"), out, sources)
        texts = {p.stem: p.read_text() for p in out.glob("*.npk")}
        kernels.check_text(texts)
        gui = [s.stem for s in sources if f"{s.stem}_cpu_fb" in texts]
        plain = [s.stem for s in sources if s.stem not in gui]
        programs = [kernel_harness(out, s) for s in gui] + [host_harness(out, f"host_{s}", [s]) for s in gui]
        programs += [host_harness(out, f"host{k}", plain[k::3]) for k in range(3)] + [runtime_harness(out)]
        irs = list(pool.map(compile_only, programs))
        n_kernels = sum(len(kernels.entry_points(t)) for n, t in texts.items() if n.endswith("_cpu_fb"))
        note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
        if nikos:
            faults = [pool.submit(caught, item, out, work) for item in FAULTS]
            found = list(pool.map(verify, irs))
            names = [f.result() for f in faults]
            checks, traps, dead = map(sum, zip(*found))
            note = (f"NIKOS proves all {checks} checks for every tile, time and parameter, and that {dead} of {traps} traps are out of reach, the rest being measures of loops and conversions of the host's floats; "
                    f"{len(names)}/{len(FAULTS)} planted faults caught")
    print(f"WP-SHD-27 PASS (AT-SHD-17, AT-SHD-24): the {len(texts) - 1} generated modules of {len(sources)} shaders, {n_kernels} kernels among them, and q16_rt.npk compile with no-wildx, "
          f"no kernel has an operator that could trap; {note}")


if __name__ == "__main__":
    main()
