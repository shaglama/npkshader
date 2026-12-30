#!/usr/bin/env python3
"""WP-SHD-16 (PORT-SHD-12, AT-SHD-06, Tier 0 part of AT-SHD-18): verifies the UI shaders that come with npkshader,
src/api_cli/stdlib_ui/*.npksl, and the module that embeds them, src/api_cli/stdlib_ui_sdf.npk.

  - The module is what scripts/gen_stdlib_ui.py writes, and holds the shaders byte for byte.
  - wp16_stdlib_ui.npk, at -O0 and -O2, compiles each embedded shader from memory under both block layouts: checks
    and safety passes, the range analysis with `deny` (which makes them class A, blueprint section 2.5), SPIR-V,
    host structs and CPU kernel. (The SPIR-V words are goldens of wp11; wp14 compiles the host structs.)
  - The CPU kernels compile unedited with no-wildx and draw the same pixels whole and in tiles of any shape, at -O0
    and -O2.
  - Their pixels are within the class A limits (3 per channel, 46 dB) of tests/golden/stdlib_ui/lavapipe.zip: the
    cases of AT-SHD-18, three parameter sets each at 97 x 41 and 256 x 256, rendered once on Mesa's lavapipe from the
    SPIR-V this repository emits (`<shader>.<set>.<size>.<time>.rgba`, RGBA8, tightly packed). A shader that does not
    read the clock has one time. WP-SHD-22 repeats the comparison live.
  - Planted faults in copies of the shaders are caught.

After changing a shader: scripts/gen_stdlib_ui.py, `--update-golden` of wp11, and new images for the archive."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/wp11_emit_spirv"), str(ROOT / "tests/wp15_cpu_kernel")]
from wp11_emit_spirv import build_o0  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
from wp15_cpu_kernel import i, u  # noqa: E402

PROG = ROOT / "tests/wp16_stdlib_ui/wp16_stdlib_ui.npk"
GENERATOR = ROOT / "scripts/gen_stdlib_ui.py"
SHADERS = sorted((ROOT / "src/api_cli/stdlib_ui").glob("*.npksl"))
IMAGES = ROOT / "tests/golden/stdlib_ui/lavapipe.zip"
SIZES = ((97, 41), (256, 256))
TIMES = (0.0, 0.5, 1.015625)
READ_THE_CLOCK = ("gauge", "shimmer")


def wave(step: float, shift: float) -> list[float]:
    return [round(.5 + .38 * math.sin(k * step + shift) + .1 * math.sin(k * 2.3 + shift), 4) for k in range(64)]


SPIKES = [round(.2 + .05 * math.sin(k), 4) if k % 13 else .95 for k in range(64)]

# Parameters as the words of the host struct, in the order of its members.
SETS: dict[str, list[list]] = {
    "canvas_grid": [
        [.11, .12, .14, 1., .3, .32, .36, .8, .45, .5, .6, 1., 20.25, -7.5, 16., 1., i(4), u(0)],
        [.96, .96, .97, 1., .6, .62, .7, 1., .2, .3, .8, 1., 0., 0., 24., 3., i(5), u(1)],
        [0., 0., 0., 0., 1., 1., 1., .5, 1., .5, .2, 1., 100., 33.3, 6.7, .5, i(8), u(0)]],
    "color_picker": [
        [29., u(0), .8, .7, 24., 6., 14.],
        [260., u(1), .45, .6, 20., 4., 12.],
        [120., u(1), .2, .9, 8., 2., 8.]],
    "gauge": [
        [.25, .27, .3, 1., .2, .8, .4, 1., .95, .3, .2, 1., .65, -135., 270., 22., i(0)],
        [1., 1., 1., .12, .3, .6, 1., 1., .3, .6, 1., 1., .25, 0., 360., 10., i(45)],
        [.1, .1, .1, .5, .9, .2, .6, 1., .2, .9, .9, .7, 1., 36., 360., 60., i(-37)]],
    "shimmer": [
        [.24, .25, .28, 1., .42, .44, .5, 1., 18., 12., 9., .6, .3, i(45), i(8)],
        [.85, .86, .88, 1., .97, .97, .99, 1., 0., 8., 16., 1., .4, i(48), i(1)],
        [.2, .4, .9, .6, 1., 1., 1., .9, 10.5, 3.25, 2.5, .33, .15, i(37), i(3)]],
    "sparkline": [
        [*wave(.21, 0), .35, .75, 1., 1., .35, .75, 1., .35, 1., .35, .25, 1., .75, .8, .25, 2., i(64), i(10)],
        [*SPIKES, .4, .9, .5, 1., .4, .9, .5, .5, 1., .6, .1, 1., .6, 0., 0., 1., i(64), i(0)],
        [*wave(1.1, 1), 1., 1., 1., .9, .7, .3, 1., .6, 1., .2, .4, .8, 2., 1., .7, 5., i(12), i(60)]],
}
KERNELS = [(name, name, "A", sets) for name, sets in SETS.items()]


def jobs(sizes: tuple[tuple[int, int], ...] = SIZES, only: str = "") -> list[kernels.Job]:
    return [(f"{name}.{k}.{w}x{h}.{t:g}", no, w, h, t, kernels.words(values)) for no, (name, sets) in enumerate(SETS.items())
            for k, values in enumerate(sets) for w, h in sizes for t in (TIMES if name in READ_THE_CLOCK else (0.5,)) if only in ("", name)]


def check_images(images: dict[str, bytes], complete: bool = True) -> int:
    with zipfile.ZipFile(IMAGES) as z:
        gpu = {n.removesuffix(".rgba"): z.read(n) for n in z.namelist()}
    assert not complete or set(gpu) == set(images), f"images to add to or remove from {IMAGES.name}: {sorted(set(images) ^ set(gpu))}"
    for name, cpu in sorted(images.items()):
        w, h = map(int, name.split(".")[2].split("x"))
        kernels.compare(name, "A", gpu[name], cpu, w, h)
    return len(images)


def check_embedding(work: Path) -> None:
    r = subprocess.run([sys.executable, str(GENERATOR), "--check"], text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stderr
    prefix = kernels.build(PROG, work / "bin")
    for level in ("O0", "O2"):
        files = [work / f"{level}.{p.name}" for p in SHADERS]
        r = subprocess.run([f"{prefix}.{level}", *map(str, files)], check=False)
        assert r.returncode == 0, f"wp16_stdlib_ui.{level} exited {r.returncode}"
        for p, f in zip(SHADERS, files):
            assert p.read_bytes() == f.read_bytes(), f"the embedded {p.stem} differs from {p.name}"


def write_kernels(driver: Path, out: Path, shaders: list[Path]) -> dict[str, str]:
    texts = kernels.generate(driver, out, shaders)
    reports = {n: t for n, t in texts.items() if n.endswith(".ranges") and t}
    assert not reports, f"values that can leave the Q16.16 range: {reports}"
    kernels.check_text(texts)
    return texts


# (name, shader, target, replacement)
FAULTS = [
    ("range_not_limited", "sparkline", "saturate(px.x / rect_px.x) * shown", "px.x / rect_px.x * shown"),
    ("green_and_blue_swapped", "color_picker", "vec3<f32>(6.0, 10.0, 8.0)", "vec3<f32>(6.0, 8.0, 10.0)"),
    ("band_more_upright", "shimmer", "(px.x + px.y * 0.35)", "(px.x + px.y * 0.31)"),
    ("end_not_round", "gauge", "length(q - tip * radius)", "16384.0"),
    ("dots_all_major", "canvas_grid", "major = dot_cover * is_major.x * is_major.y;", "major = dot_cover * is_major.x;"),
]


def caught(item: tuple[str, str, str, str], work: Path, driver: Path) -> str:
    name, shader, target, repl = item
    copies = work / name
    copies.mkdir()
    for p in SHADERS:
        text = p.read_text()
        assert p.stem != shader or text.count(target) == 1, f"planted fault {name}: its target is not unique in {p.name}"
        (copies / p.name).write_text(text.replace(target, repl) if p.stem == shader else text)
    try:
        texts = write_kernels(driver, copies / "out", sorted(copies.glob("*.npksl")))
        program = build_o0(kernels.host_program(copies / "out", texts, KERNELS), copies / "runner")
        check_images(kernels.render(program, copies / "images", jobs(((97, 41),), shader)), complete=False)
    except AssertionError as why:
        return f"{name}: {str(why).splitlines()[0][:200]}"
    raise RuntimeError(f"planted fault {name} was not caught")


def check_stale(work: Path) -> str:
    """The generator notices a shader that was changed without it."""
    copy = work / "stale"
    (copy / "scripts").mkdir(parents=True)
    shutil.copy2(GENERATOR, copy / "scripts")
    shutil.copytree(ROOT / "src/api_cli", copy / "src/api_cli")
    shader = copy / "src/api_cli/stdlib_ui/gauge.npksl"
    shader.write_text(shader.read_text().replace("0.5", "0.25", 1))
    r = subprocess.run([sys.executable, str(copy / "scripts/gen_stdlib_ui.py"), "--check"], text=True, capture_output=True, check=False)
    if r.returncode == 0:
        raise RuntimeError("planted fault stale_module was not caught")
    return f"stale_module: {r.stderr.strip()}"


def main() -> None:
    assert not sys.argv[1:], __doc__
    assert [p.stem for p in SHADERS] == list(SETS), "every shader needs its parameter sets, in the order of the files"
    with tempfile.TemporaryDirectory(prefix="npkshader-wp16-") as tmp, ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        work = Path(tmp)
        embedding = pool.submit(check_embedding, work)
        driver = build_o0(kernels.PROG, work / "driver")
        faults = [pool.submit(caught, f, work, driver) for f in FAULTS]
        texts = write_kernels(driver, work / "kernels", SHADERS)
        runner = kernels.build(kernels.host_program(work / "kernels", texts, KERNELS), work / "runner")
        n_fns = kernels.check_kernel_ir(Path(f"{runner}.ll"), len(KERNELS))
        o0 = pool.submit(kernels.render, Path(f"{runner}.O0"), work / "images_o0", jobs(SIZES[:1]))
        images = kernels.render(Path(f"{runner}.O2"), work / "images_o2", jobs())
        assert all(images[n] == v for n, v in o0.result().items()), "kernels draw different pixels at -O0 and -O2"
        compared = check_images(images)
        embedding.result()
        messages = [check_stale(work), *(f.result() for f in faults)]
    if "-v" in os.environ.get("WP16_FLAGS", ""):
        print("\n".join(messages))
    print(
        f"WP-SHD-16 PASS (PORT-SHD-12, AT-SHD-06, AT-SHD-18 Tier 0): {len(SHADERS)} UI shaders ({', '.join(SETS)}) embedded unchanged, compile from "
        f"memory under scalar and std layout with deny_cpu_range, {n_fns} kernel IR funcs with 0 floats/indirect/recursion/checked arithmetic, "
        f"{compared} images within the class A limits of lavapipe, equal in tiles of any shape and at -O0 and -O2, "
        f"{len(messages)}/{len(FAULTS) + 1} planted faults caught"
    )


if __name__ == "__main__":
    main()
