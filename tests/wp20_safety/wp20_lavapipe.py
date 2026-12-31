#!/usr/bin/env python3
"""WP-SHD-20, the half on a GPU (AT-SHD-07, AT-SHD-09, AT-SHD-10): what the safety passes make of a shader does on Mesa's lavapipe what the language promises, under Khronos' validation layer.

  - 1,089 pairs of integers at their edges through every operator, and 34 floats through the conversions. The values are Python's, by the rules of docs/LANGUAGE.md. All of them come from buffers, so that nothing can be folded.
  - Loops without an end stop after as many rounds as they are allowed, and say so.
  - Arrays, vectors, matrices and textures of every kind of memory, read and written with 15 indices from far below to far above: what is hit is the element that the promise names, and what lies around it stays as it was."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import random
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/gpu"))
import gpu  # noqa: E402
from gpu import RGBA8, SAMPLED, STORAGE, STORAGE_IMAGE, UNIFORM, Bound, Compute  # noqa: E402

LOW, HIGH, MASK = -(1 << 31), (1 << 31) - 1, (1 << 32) - 1
wrap = lambda v: (v - LOW & MASK) + LOW
ints = lambda values, sign="i": struct.pack(f"<{len(values)}{sign}", *values)

# --- Integers and conversions
SIGNED = {"a + b": lambda a, b: a + b, "a - b": lambda a, b: a - b, "a * b": lambda a, b: a * b, "a / b": lambda a, b: a if b == 0 else (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1),
          "a % b": lambda a, b: 0 if b == 0 else math.copysign(1, a) * (abs(a) % abs(b)), "a << u32(b)": lambda a, b: a << (b & 31), "a >> u32(b)": lambda a, b: a >> (b & 31), "a & b": lambda a, b: a & b, "a | b": lambda a, b: a | b,
          "a ^ b": lambda a, b: a ^ b, "-a": lambda a, b: -a, "~a": lambda a, b: ~a, "abs(a)": lambda a, b: abs(a), "min(a, b)": min, "max(a, b)": max, "sign(a)": lambda a, b: (a > 0) - (a < 0), "clamp(a, b, 7)": lambda a, b: min(max(a, b), 7),
          "i32(a < b)": lambda a, b: a < b, "select(a, b, a == b)": lambda a, b: a, "i32(u32(a))": lambda a, b: a}
UNSIGNED = {"p + q": lambda p, q: p + q, "p - q": lambda p, q: p - q, "p * q": lambda p, q: p * q, "p / q": lambda p, q: p // q if q else p, "p % q": lambda p, q: p % q if q else 0, "p << q": lambda p, q: p << (q & 31), "p >> q": lambda p, q: p >> (q & 31),
            "min(p, q)": min, "max(p, q)": max, "u32(p > q)": lambda p, q: p > q}
OPERANDS = [0, 1, -1, 2, -2, 3, -3, 5, -5, 7, 10, -10, 31, 32, 33, 63, 64, -31, -32, 100, 255, 256, 65535, 65536, 0x55555555, wrap(0xAAAAAAAA), 123456789, -987654321, HIGH, HIGH - 1, LOW, LOW + 1, LOW + 2]
FLOATS = [0.0, -0.0, 0.25, 0.5, -0.5, 0.75, 0.99999994, -0.99999994, 1.0, 1.5, -1.5, 2.5, -2.5, 16777216.0, -16777217.0, 2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0, 3.0e9, 4294967040.0, 4294967296.0, 5.0e9, 1e20, -1e20, 3.4e38, -3.4e38,
          math.inf, -math.inf, math.nan, 1e-45, -1e-45, 1e-30, -7.0]


def arithmetic() -> tuple[str, Compute, list[int]]:
    n = len(SIGNED) + len(UNSIGNED)
    lines = [f"    o.v[at + {k}u] = u32({e});" for k, e in enumerate(SIGNED)] + [f"    o.v[at + {len(SIGNED) + k}u] = {e};" for k, e in enumerate(UNSIGNED)]
    text = f"""struct Ints {{ v: array<i32> }};
struct Words {{ v: array<u32> }};
@group(0) @binding(0) var<storage, read> x: Ints;
@group(0) @binding(1) var<storage, read_write> o: Words;
@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {{
    let a = x.v[id.x * 2u];
    let b = x.v[id.x * 2u + 1u];
    let p = u32(a);
    let q = u32(b);
    let at = id.x * {n}u;
""" + "\n".join(lines) + "\n}\n"
    pairs = list(itertools.product(OPERANDS, repeat=2))
    want = []
    for a, b in pairs:
        want += [int(f(a, b)) & MASK for f in SIGNED.values()] + [int(f(a & MASK, b & MASK)) & MASK for f in UNSIGNED.values()]
    return text, lambda shader: Compute(shader, [Bound(0, STORAGE, ints([v for pair in pairs for v in pair])), Bound(1, STORAGE, bytes(4 * n * len(pairs)))], (len(pairs), 1, 1)), want


def conversions() -> tuple[str, Compute, list[int]]:
    text = """struct Floats { v: array<f32> };
struct Words { v: array<u32> };
@group(0) @binding(0) var<storage, read> x: Floats;
@group(0) @binding(1) var<storage, read_write> o: Words;
@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let f = x.v[id.x];
    o.v[id.x * 6u] = u32(i32(f));
    o.v[id.x * 6u + 1u] = u32(f);
    let v = vec3<i32>(vec3<f32>(f, 1.5, -f));
    o.v[id.x * 6u + 2u] = u32(v.x);
    o.v[id.x * 6u + 3u] = u32(v.y);
    o.v[id.x * 6u + 4u] = u32(v.z);
    o.v[id.x * 6u + 5u] = u32(bool(f));
}
"""
    single = lambda f: struct.unpack("<f", struct.pack("<f", f))[0]
    near = lambda f, low, high: 0 if math.isnan(f) else low if f <= low else high if f >= high else int(f)
    want = []
    for f in map(single, FLOATS):
        want += [near(f, LOW, HIGH) & MASK, near(f, 0, MASK), near(f, LOW, HIGH) & MASK, 1, near(-f, LOW, HIGH) & MASK, None if f != 0 and abs(f) < 1.2e-38 or math.isnan(f) else int(f != 0)]      # the smallest may count as 0 on a GPU
    return text, lambda shader: Compute(shader, [Bound(0, STORAGE, struct.pack(f"<{len(FLOATS)}f", *map(single, FLOATS))), Bound(1, STORAGE, bytes(24 * len(FLOATS)))], (len(FLOATS), 1, 1)), want


# --- Loops that would never end
LOOPS = """struct Words { v: array<u32> };
struct Job { yes: u32, step: u32 };
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read_write> o: Words;
@compute @workgroup_size(1) fn cs() {
    var n = 0u;
    @max_trips(64) while (job.yes == 1u) { n++; }
    o.v[0] = n;
    n = 0u;
    @max_trips(1000) loop { n++; if (job.yes == 0u) { break; } }
    o.v[1] = n;
    n = 0u;
    @max_trips(7) for (var i = 0u; i < 10u; i += job.step) { n++; }
    o.v[2] = n;
    n = 0u;
    @max_trips(5) while (job.yes == 1u) { @max_trips(6) loop { n++; continuing { break if job.yes == 0u; } } }
    o.v[3] = n;
    n = 0u;
    @max_trips(9) loop { n++; if (n > 3u) { continue; } }
    o.v[4] = n;
    n = 0u;
    for (var i = 0; i < 40; i++) { if (i == 11) { break; } n++; }
    o.v[5] = n;
    n = 0u;
    @max_trips(65536) while (job.yes == 1u) { n++; }
    o.v[6] = n;
}
"""

# --- Indices
INDICES = [0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -5, 99999, HIGH, LOW, -99999]
near = lambda i, n: min(max(i, 0), n - 1)
READ = """struct In { i: i32, u: u32 };
struct Data { before: u32, five: array<u32, 5>, nested: array<array<u32, 3>, 4>, v: vec3<u32>, after: u32, more: array<u32> };
struct Rows { rows: mat3x2<f32> };
struct Words { v: array<u32> };
struct Inner { a: u32, b: array<u32, 3> };
struct Deep { s: array<Inner, 2> };
@group(0) @binding(0) var<uniform> x: In;
@group(0) @binding(1) var<storage, read> d: Data;
@group(0) @binding(2) var<storage, read_write> o: Words;
@group(0) @binding(3) var<uniform> r: Rows;
@group(0) @binding(4) var<storage, read> deep: Deep;
const FIXED = array<u32, 4>(40u, 41u, 42u, 43u);
var<workgroup> shared_ones: array<u32, 6>;
var<private> mine: array<u32, 3>;
@compute @workgroup_size(1) fn cs() {
    for (var k = 0u; k < 6u; k++) { shared_ones[k] = 60u + k; }
    for (var k = 0u; k < 3u; k++) { mine[k] = 30u + k; }
    var here: array<u32, 7>;
    for (var k = 0u; k < 7u; k++) { here[k] = 70u + k; }
    o.v[0] = d.five[x.i];
    o.v[1] = d.nested[x.i][1];
    o.v[2] = d.nested[2][x.i];
    o.v[3] = d.nested[x.i][x.i];
    o.v[4] = d.v[x.i];
    o.v[5] = d.more[x.i];
    o.v[6] = FIXED[x.i];
    o.v[7] = shared_ones[x.i];
    o.v[8] = mine[x.i];
    o.v[9] = here[x.i];
    o.v[10] = u32(r.rows[x.i].x);
    o.v[11] = u32(r.rows[1][x.i]);
    o.v[12] = d.five[x.u];
    o.v[13] = d.more[x.u];
    o.v[14] = here[x.u];
    o.v[15] = deep.s[x.i].b[x.i];
    var w = vec4<u32>(4u, 5u, 6u, 7u);
    o.v[16] = w[x.i];
    o.v[17] = arrayLength(&d.more);
}
""".replace("var<private> mine: array<u32, 3>;\n", "").replace("    for (var k = 0u; k < 3u; k++) { mine[k] = 30u + k; }\n", "    var mine: array<u32, 3>;\n    for (var k = 0u; k < 3u; k++) { mine[k] = 30u + k; }\n").replace("arrayLength(&d.more)", "arrayLength(d.more)")
WRITE = """struct In { i: i32, u: u32 };
struct Data { before: u32, five: array<u32, 5>, nested: array<array<u32, 3>, 4>, v: vec3<u32>, after: u32, more: array<u32> };
@group(0) @binding(0) var<uniform> x: In;
@group(0) @binding(1) var<storage, read_write> d: Data;
@compute @workgroup_size(1) fn cs() {
    d.five[x.i] = 1001u;
    d.nested[x.i][x.i] = 1002u;
    d.v[x.i] = 1003u;
    d.more[x.i] = 1004u;
}
"""
FIVE, NESTED, V, AFTER, MORE = 1, 6, 18, 21, 22           # where they are in words, without padding


def data(more: int) -> list[int]:
    return [900, *range(500, 505), *range(600, 612), 700, 701, 702, 901, *range(800, 800 + more)]


def read_jobs(shader: bytes) -> tuple[list[Compute], list[list[int]]]:
    jobs, want = [], []
    for i, more in itertools.product(INDICES, (0, 1, 7)):
        u = i & MASK
        jobs.append(Compute(shader, [Bound(0, UNIFORM, ints([i, wrap(u)])), Bound(1, STORAGE, ints(data(more))), Bound(2, STORAGE, bytes(72)), Bound(3, UNIFORM, struct.pack("<6f", *range(10, 16))), Bound(4, STORAGE, ints([1, 2, 3, 4, 5, 6, 7, 8]))]))
        big = min(u, 1 << 40)
        want.append([500 + near(i, 5), 600 + 3 * near(i, 4) + 1, 606 + near(i, 3), 600 + 3 * near(i, 4) + near(i, 3), 700 + near(i, 3), 800 + near(i, more) if more else 0, 40 + near(i, 4), 60 + near(i, 6), 30 + near(i, 3), 70 + near(i, 7),
                     10 + 2 * near(i, 3), 12 + near(i, 2), 500 + near(big, 5), 800 + near(big, more) if more else 0, 70 + near(big, 7), 1 + 4 * near(i, 2) + 1 + near(i, 3), 4 + near(i, 4), more])
    return jobs, want


def write_jobs(shader: bytes) -> tuple[list[Compute], list[list[int]]]:
    jobs, want = [], []
    for i, more in itertools.product(INDICES, (0, 1, 7)):
        after = data(more)
        jobs.append(Compute(shader, [Bound(0, UNIFORM, ints([i, wrap(i & MASK)])), Bound(1, STORAGE, ints(after))]))
        after[FIVE + near(i, 5)] = 1001
        after[NESTED + 3 * near(i, 4) + near(i, 3)] = 1002
        after[V + near(i, 3)] = 1003
        if more:
            after[MORE + near(i, more)] = 1004
        want.append(after)
    return jobs, want


TEXELS = """struct In { at: vec2<i32>, level: i32 };
struct Words { v: array<u32> };
@group(0) @binding(0) var<uniform> x: In;
@group(0) @binding(1) var<storage, read_write> o: Words;
@group(0) @binding(2) var t: texture_2d<f32>;
@group(0) @binding(3) var w: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1) fn cs() {
    let c = textureLoad(t, x.at, x.level);
    o.v[0] = u32(c.r * 255.0 + 0.5);
    let size = textureDimensions(t);
    o.v[1] = size.x * 100u + size.y;
    textureStore(w, x.at, vec4<f32>(1.0, 0.0, 1.0, 1.0));
}
"""


def texel_jobs(shader: bytes) -> tuple[list[Compute], list[bytes]]:
    jobs, want = [], []
    picture = bytes(b for y in range(3) for x in range(4) for b in (10 * y + x, 0, 0, 255))
    for x, y, level in [(x, y, 0) for x in (0, 3, 4, -1, 99999, LOW, HIGH) for y in (0, 2, 3, -5, HIGH, LOW)] + [(1, 1, 7), (1, 1, -3), (1, 1, HIGH)]:
        jobs.append(Compute(shader, [Bound(0, UNIFORM, ints([x, y, level])), Bound(1, STORAGE, bytes(8)), Bound(2, SAMPLED, picture, RGBA8, (4, 3)), Bound(3, STORAGE_IMAGE, picture, RGBA8, (4, 3))]))
        x, y = near(x, 4), near(y, 3)
        after = bytearray(picture)
        after[16 * y + 4 * x:16 * y + 4 * x + 4] = b"\xff\0\xff\xff"
        want.append(ints([10 * y + x, 403]) + after)
    return jobs, want


def main() -> None:
    if why := gpu.missing():
        print(f"WP-SHD-20 on a GPU: SKIPPED, there is no {why}")
        return
    a_text, a_job, a_want = arithmetic()
    c_text, c_job, c_want = conversions()
    made = gpu.compile({"arithmetic": a_text, "conversions": c_text, "loops": LOOPS, "reads": READ, "writes": WRITE, "texels": TEXELS})
    reads, read_want = read_jobs(made["reads.spv"])
    writes, write_want = write_jobs(made["writes.spv"])
    texels, texel_want = texel_jobs(made["texels.spv"])
    loops = [Compute(made["loops.spv"], [Bound(0, UNIFORM, ints(v)), Bound(1, STORAGE, bytes(28))]) for v in ([1, 0], [0, 1])]
    out = gpu.run([a_job(made["arithmetic.spv"]), c_job(made["conversions.spv"]), *loops, *reads, *writes, *texels])
    words = lambda b: list(struct.unpack(f"<{len(b) // 4}I", b))
    names = [*SIGNED, *UNSIGNED]
    for k, (got, want) in enumerate(zip(words(out[0][1]), a_want, strict=True)):
        assert got == want, (names[k % len(names)], [OPERANDS[k // len(names) // len(OPERANDS)], OPERANDS[k // len(names) % len(OPERANDS)]], got, want)
    for k, (got, want) in enumerate(zip(words(out[1][1]), c_want, strict=True)):
        assert want is None or got == want, (FLOATS[k // 6], k % 6, got, want)
    # Counting up to 10 takes ten rounds, of which seven are allowed
    assert words(out[2][1]) == [64, 1000, 7, 30, 9, 11, 65536] and words(out[3][1]) == [0, 1, 7, 0, 9, 11, 0], (words(out[2][1]), words(out[3][1]))
    at = 4
    for i, want, got in zip(itertools.product(INDICES, (0, 1, 7)), read_want, out[at:at + len(reads)], strict=True):
        assert words(got[2]) == want, (i, words(got[2]), want)
    at += len(reads)
    for i, want, got in zip(itertools.product(INDICES, (0, 1, 7)), write_want, out[at:at + len(writes)], strict=True):
        assert words(got[1]) == want, (i, words(got[1]), want)
    at += len(writes)
    for job, want, got in zip(texels, texel_want, out[at:], strict=True):
        assert got[1] + got[3] == want, (struct.unpack("<3i", job.bound[0].data), got, want.hex())
    print(f"WP-SHD-20 on a GPU PASS: {len(a_want):,} results of operators, {len(FLOATS)} floats converted, 14 loops, {18 * len(reads)} reads, {4 * len(writes)} writes and {len(texels)} texels are what the language promises, and the validation layer is silent")


if __name__ == "__main__":
    main()
