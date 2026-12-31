#!/usr/bin/env python3
"""WP-SHD-21, the half on a GPU (AT-SHD-16): bytes that the host has laid out are the shader's members, and come back as the host's.

Random structs, with structs, arrays, vectors and matrices in each other, lie in a uniform buffer; a compute shader on Mesa's lavapipe copies each into a storage buffer. In both layouts of a bundle every number of the one arrives
at its place in the other, which is another one where the rules differ, and the gaps between keep what was in them. The places are those that wp21_layout.py works out by the specifications, and which the generated host modules have, too:
that they do is tested there for the same structs."""

from __future__ import annotations

from pathlib import Path
import random
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/gpu"), str(ROOT / "tests/wp21_layout")]
import gpu  # noqa: E402
from gpu import STORAGE, UNIFORM, Bound, Compute  # noqa: E402
from wp21_layout import Maker, layout, up  # noqa: E402

STRUCTS = 200
RULES = {"scalar": ("scalar", "scalar"), "std": ("std140", "std430")}           # of the uniform buffer, and of the storage buffer


def leaves(t: tuple, rule: str, base: int = 0) -> list[int]:
    """Where each number is"""
    if t[0] == "scalar":
        return [base]
    if t[0] == "vec":
        return [base + 4 * k for k in range(t[1])]
    if t[0] == "mat":
        return leaves(("array", ("vec", t[2]), t[1]), rule, base)
    if t[0] == "array":
        align, size, _ = layout(t[1], rule)
        stride = up(size, up(align, 16) if rule == "std140" else align)
        return [at for k in range(t[2]) for at in leaves(t[1], rule, base + k * stride)]
    out, at = [], 0
    for m in t[2]:
        align, size, _ = layout(m, rule)
        at = up(at, align)
        out += leaves(m, rule, base + at)
        at += size
    return out


def main() -> None:
    if why := gpu.missing():
        print(f"WP-SHD-21 on a GPU: SKIPPED, there is no {why}")
        return
    rng = random.Random(21)
    made, seed = [], 1000
    while len(made) < STRUCTS:
        maker, seed = Maker(seed), seed + 1
        t, name = maker.struct("Whole", 0)
        if len(leaves(t, "scalar")) <= 1000:            # more of them in one assignment keep lavapipe's compiler busy for a long time
            made.append((t, name, "\n".join(maker.decls).replace("bool", "u32")))          # a truth value comes back as 0 or 1: see below
    jobs, want = [], []
    for rules, (first, second) in RULES.items():
        texts = {f"s{k}": text + f"\n@group(0) @binding(0) var<uniform> from_host: {name};\n@group(0) @binding(1) var<storage, read_write> to_host: {name};\n@compute @workgroup_size(1) fn cs() {{ to_host = from_host; }}\n" for k, (_, name, text) in enumerate(made)}
        modules = gpu.compile(texts, "--target=spirv16", f"--layout={rules}")
        for k, (t, *_) in enumerate(made):
            sent, back = bytearray(rng.randbytes(layout(t, first)[1])), bytearray(rng.randbytes(layout(t, second)[1]))
            places = list(zip(leaves(t, first), leaves(t, second), strict=True))
            for a, _ in places:             # a number that is one as `f32`, too
                sent[a:a + 4] = struct.pack("<f", rng.uniform(-1e6, 1e6))
            after = bytearray(back)
            for a, b in places:
                after[b:b + 4] = sent[a:a + 4]
            jobs.append(Compute(modules[f"s{k}.spv"], [Bound(0, UNIFORM, bytes(sent)), Bound(1, STORAGE, bytes(back))]))
            want.append((rules, k, len(places), bytes(after)))
    truths = gpu.compile({"truths": "struct T { a: bool, b: vec3<bool>, c: array<bool, 2> };\n@group(0) @binding(0) var<uniform> x: T;\n@group(0) @binding(1) var<storage, read_write> y: T;\n@compute @workgroup_size(1) fn cs() { y = x; }\n"})
    jobs.append(Compute(truths["truths.spv"], [Bound(0, UNIFORM, struct.pack("<6I", 0, 1, 2, 0xFFFFFFFF, 0x80000000, 0)), Bound(1, STORAGE, bytes(24))]))
    gaps, out = 0, gpu.run(jobs)
    assert out.pop()[1] == struct.pack("<6I", 0, 1, 1, 1, 1, 0), "truth values"
    for (rules, k, n, after), got in zip(want, out, strict=True):
        assert got[1] == after, (rules, made[k][2], got[1].hex(), after.hex())
        gaps += len(after) - 4 * n
    print(f"WP-SHD-21 on a GPU PASS: {STRUCTS} random structs in both layouts, {sum(n for _, _, n, _ in want):,} numbers arrive where the host has them, and {gaps:,} bytes of gaps are untouched")


if __name__ == "__main__":
    main()
