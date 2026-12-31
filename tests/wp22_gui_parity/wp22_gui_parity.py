#!/usr/bin/env python3
"""WP-SHD-22 (AT-SHD-13, AT-SHD-18, AT-SHD-21): a `@gui_fragment` draws the same on a GPU and with its CPU kernel. The GPU is Mesa's lavapipe, driven by npkvulkan with Khronos' validation layer listening; nothing here is a recorded picture.

  - The five shaders of the UI library, at 97 x 41 and 256 x 256 with three sets of parameters each and at several times: no channel of a pixel differs by more than 3 of 255, and PSNR is 46 dB or more (class A).
  - The other 16 kernels of the test shaders, five of them from tests/corpus, by the rule of their class (wp15_cpu_kernel.py has them); those that leave the kernel's range only have to complete.
  - One program draws two widgets on the GPU, frame after frame. Then the process with the Vulkan driver is killed, and the very next frame comes from the kernels: up to there every frame is the same as without the accident, and after it
    each one is what the GPU would have drawn, within the same limits (AT-SHD-21)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/gpu"), str(ROOT / "tests/wp11_emit_spirv"), str(ROOT / "tests/wp15_cpu_kernel"), str(ROOT / "tests/wp16_stdlib_ui")]
import gpu  # noqa: E402
from gpu import BGRA8, FRAGMENT, OVER, Draw  # noqa: E402
from wp11_emit_spirv import build_o0  # noqa: E402
import wp15_cpu_kernel as kernels  # noqa: E402
import wp16_stdlib_ui as library  # noqa: E402

BIG = (256, 256)
ALL = [*kernels.KERNELS, *library.KERNELS]
SOURCES = [*kernels.SOURCES, *library.SHADERS]


def jobs(texts: dict[str, str]) -> list[kernels.Job]:
    """Those of wp15, the corpus once more in a larger picture, and those of wp16, whose kernels come after the others"""
    first = kernels.all_jobs(texts)
    larger = [(f"{name}.large", no, *BIG, t, data) for name, no, w, h, t, data in first if (w, h) == (kernels.WIDTH, kernels.HEIGHT) and kernels.KERNELS[no][0].startswith("g0")]
    return first + larger + [(name, no + len(kernels.KERNELS), *more) for name, no, *more in library.jobs()]


def swapped(pixels: bytes) -> bytes:
    out = bytearray(pixels)
    out[0::4], out[2::4] = pixels[2::4], pixels[0::4]
    return bytes(out)


def draw(todo: list[kernels.Job], entries: list[str]) -> dict[str, bytes]:
    """The same jobs on the GPU, blue first. The vertex shader is the one that npkshaderc writes beside the fragment shader"""
    made = gpu.compile({p.stem: p.read_text() for p in SOURCES})
    out = []
    for name, no, w, h, t, data in todo:
        source = ALL[no][0]
        out.append(Draw(made[f"{source}.vert.spv"], made[f"{source}.{entries[no]}.spv"], (w, h), push=struct.pack("<3f", w, h, t), push_stages=FRAGMENT, block=data, format=BGRA8, blend=OVER))
    return {job[0]: got[-1] for job, got in zip(todo, gpu.run(out))}


def parity(work: Path) -> tuple[int, int, float]:
    texts = kernels.generate(build_o0(kernels.PROG, work / "generator"), work / "kernels", SOURCES)
    entries = [entry or kernels.entry_points(texts[f"{source}_cpu_fb"])[0] for source, entry, _, _ in ALL]
    todo = jobs(texts)
    with ThreadPoolExecutor() as pool:
        drawn = pool.submit(draw, todo, entries)
        program = kernels.build(kernels.host_program(work / "kernels", texts, ALL), work / "runner")
        by_cpu, by_gpu = kernels.render(Path(f"{program}.O2"), work / "images", todo), drawn.result()
    compared, most, wrong = 0, 0, []
    for name, no, w, h, _, _ in todo:
        cls = ALL[no][2]
        if cls == "C":
            continue
        if cls == "W":
            assert set(by_gpu[name]) == {255}, f"{name}: a construct of k06_same_meaning means something else on the GPU"
        try:
            # On targets of a few pixels a single one is more than the 2 % of class B
            kernels.compare(name, "A" if cls == "B" and w < 8 else cls, swapped(by_gpu[name]), by_cpu[name], w, h)
        except AssertionError as why:
            wrong.append(str(why))
        compared += 1
        if cls == "A":
            most = max(most, max(abs(a - b) for a, b in zip(by_gpu[name], by_cpu[name])))
    assert not wrong, "\n".join(wrong)
    return len(todo), compared, most


FRAMES, W, H = 8, 160, 120                       # as in switch.npk.in


def switch(work: Path) -> int:
    out = work / "switch"
    out.mkdir()
    tool = gpu.built(ROOT / "src/api_cli/npkshaderc_main.npk")
    done = subprocess.run([tool, "-o", out, "--target=npk-refl,npk-cpu-simd,npk-spv", *(ROOT / f"src/api_cli/stdlib_ui/{n}.npksl" for n in ("color_picker", "shimmer"))], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    shutil.copy2(ROOT / "src/rt/q16_rt.npk", out)
    program = out / "switch.npk"
    program.write_text((ROOT / "tests/gpu/switch.npk.in").read_text().replace("@NPKVULKAN@", os.path.relpath(gpu.VULKAN.resolve(), out.resolve())))
    binary = f"{kernels.build(program, out / 'bin')}.O2"
    driver, frames = gpu.driver(), {}
    size = 4 * W * H
    for killed_at in 9, 0, 3:                    # 9 is never
        done = subprocess.run([binary, driver, out / "frames", str(killed_at)], env=os.environ | {"VK_DRIVER_FILES": gpu.lavapipe(), "LP_NUM_THREADS": "2"}, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, (killed_at, done.returncode, done.stderr[-1000:])
        data = (out / "frames").read_bytes()
        assert len(data) == 2 * size * FRAMES
        frames[killed_at] = [data[k:k + size] for k in range(0, len(data), size)]
    whole, compared = frames.pop(9), 0
    assert len(set(whole[1::2])) == FRAMES and len(set(whole[0::2])) == 1, "the shimmer moves, and the color picker doesn't"
    for killed_at, seen in frames.items():
        assert seen[:2 * killed_at] == whole[:2 * killed_at], "the GPU's frames before the accident are other ones"
        assert seen[2 * killed_at:] != whole[2 * killed_at:], "nothing has changed: did the kernels draw at all?"
        for k in range(2 * killed_at, 2 * FRAMES):
            kernels.compare(f"{('color_picker', 'shimmer')[k % 2]} in frame {k // 2}, killed before {killed_at}", "A", swapped(whole[k]), seen[k], W, H)
            compared += 1
    # What the user sees: the frame before the accident and the one after it
    kernels.compare("the color picker before and after the accident", "A", swapped(frames[3][4]), frames[3][6], W, H)
    return compared


def main() -> int:
    if gpu.missing():
        print(f"WP-SHD-22 SKIPPED: {gpu.missing()} is not here")
        return 0
    with tempfile.TemporaryDirectory(prefix="npkshader-wp22-") as tmp, ThreadPoolExecutor() as pool:
        after = pool.submit(switch, Path(tmp))
        ran, compared, most = parity(Path(tmp))
        switched = after.result()
    print(f"WP-SHD-22 PASS (AT-SHD-13, AT-SHD-18, AT-SHD-21): {ran} pictures of {len(ALL)} kernels drawn on lavapipe and by the CPU, {compared} within the limits of their class, those of class A at most {most}/255 apart; "
          f"with the driver killed between two frames the kernels go on, {switched} of their frames within the same limits; the validation layer is silent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
