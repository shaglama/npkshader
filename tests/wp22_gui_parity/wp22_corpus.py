#!/usr/bin/env python3
"""WP-SHD-22, the corpus (AT-SHD-13): the 30 vertex, fragment and compute shaders of tests/corpus run on Mesa's lavapipe through npkvulkan, in both layouts, and Khronos' validation layer has nothing to say. wp22_gui_parity.py does the other 10.

That they run isn't all: for each there is the same calculation in Python here, and what the shader has written is compared with it.

  - Compute shaders: every element of their buffers and every texel of their images.
  - Fragment shaders get their inputs from a triangle over the whole picture, on which every input grows evenly. The picture has 32-bit floats, but for the one that blends with two colours.
  - Vertex shaders: their triangles are filled here by the rules of Vulkan, and every pixel that isn't on an edge must have what the shader gave to the corners, in perspective."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import struct
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/gpu"))
import gpu  # noqa: E402
from gpu import BGRA8, FRAGMENT, R32F, R32UI, RG32F, RGB32F, RGBA32F, RGBA8, SAMPLED, SAMPLER, STORAGE, STORAGE_IMAGE, TWO_COLORS, UNIFORM, VERTEX, Bound, Compute, Draw  # noqa: E402

RGBA16UI, RG16I = 95, 82
W, H = 24, 16
WGSL = {1: "f32", 2: "vec2<f32>", 3: "vec3<f32>", 4: "vec4<f32>"}
corpus = {p.stem: p.read_text() for p in sorted((ROOT / "tests/corpus").glob("[cfv]*.npksl"))}
short = {name.split("_")[0]: name for name in corpus}

# --- Memory: a block's members as (kind, value) lie where the layout has them


def words(kind: str, values) -> bytes:
    return struct.pack(f"<{len(values)}{kind}", *values)


def block(members: list, std: bool, array_of_16: bool = True) -> bytes:
    """Members are a number (float, or an int for u32), a list of 2 to 4 numbers, ("m", columns) for a matrix, or ("a", elements) for an array. Under `std`, vectors of 3 are aligned like those of 4, and what is made of parts to 16 bytes"""
    out = bytearray()

    def put(v) -> int:
        """Appends v and returns its alignment"""
        if isinstance(v, tuple):
            for part in v[1]:
                put(part)
                if std:
                    out.extend(bytes(-len(out) % 16))
            return 16
        parts = v if isinstance(v, list) else [v]
        align = {1: 4, 2: 8, 3: 16, 4: 16}[len(parts)] if std else 4
        out.extend(bytes(-len(out) % align))
        out.extend(words("i" if isinstance(parts[0], int) else "f", parts))
        return align

    for m in members:
        if std and isinstance(m, tuple):
            out.extend(bytes(-len(out) % 16))
        put(m)
    if std and array_of_16:
        out.extend(bytes(-len(out) % 16))
    return bytes(out)


# --- Vectors
add = lambda a, b: [x + y for x, y in zip(a, b)]
sub = lambda a, b: [x - y for x, y in zip(a, b)]
mul = lambda a, k: [x * (k[i] if isinstance(k, list) else k) for i, x in enumerate(a)]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
length = lambda a: math.sqrt(dot(a, a))
normalize = lambda a: mul(a, 1 / length(a))
mix = lambda a, b, t: [x + (y - x) * (t[i] if isinstance(t, list) else t) for i, (x, y) in enumerate(zip(a, b))]
clamp = lambda v, low, high: min(max(v, low), high)
apply = lambda columns, v: [sum(c[r] * x for c, x in zip(columns, v)) for r in range(len(columns[0]))]


def smoothstep(a: float, b: float, x: float) -> float:
    t = clamp((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --- Textures

TW, TH = 16, 8


def texture(levels: int = 1) -> tuple[Bound, list[list[list[float]]]]:
    """Smooth in all four colours, a different one in each level; and its texels from 0 to 1, by level"""
    data, all = b"", []
    for level in range(levels):
        w, h = max(TW >> level, 1), max(TH >> level, 1)
        texels = [[round(127 + 100 * math.sin(.35 * x * (1 + c) + .5 * y + c + level)) for c in range(4)] for y in range(h) for x in range(w)]
        data += bytes(v for t in texels for v in t)
        all.append([[v / 255 for v in t] for t in texels])
    return Bound(1, SAMPLED, data, RGBA8, (TW, TH), levels), all


def sample(all, uv: list[float], level: int = 0) -> list[float]:
    """Linear between the texels, and the last one goes on beyond the edge"""
    w, h = max(TW >> level, 1), max(TH >> level, 1)
    x, y = uv[0] * w - .5, uv[1] * h - .5
    i, j = math.floor(x), math.floor(y)
    at = lambda i, j: all[level][clamp(j, 0, h - 1) * w + clamp(i, 0, w - 1)]
    return mix(mix(at(i, j), at(i + 1, j), x - i), mix(at(i, j + 1), at(i + 1, j + 1), x - i), y - j)


# --- What each shader gets, and what it has to answer


@dataclass
class Case:
    name: str
    text: str
    job: Callable[[dict[str, bytes], bool], Compute | Draw]
    check: Callable[[dict[int, bytes], bool], int]                          # returns how many numbers it has compared
    more: dict[str, str] = field(default_factory=dict)                      # the stage at the other end


CASES: list[Case] = []


def near(name: str, got, want, within: float) -> int:
    got, want = list(got), list(want)
    assert len(got) == len(want), (name, len(got), len(want))
    for i, (a, b) in enumerate(zip(got, want)):
        assert abs(a - b) <= within * max(1.0, abs(b)), f"{name}: number {i} is {a}, and should be {b}"
    return len(got)


def compute(name: str, bound: Callable[[bool], list[Bound]], groups: tuple[int, int, int], want: dict[int, tuple[str, list]], within: float = 1e-5) -> None:
    def check(got: dict[int, bytes], std: bool) -> int:
        return sum(near(name, struct.unpack(f"<{len(got[b]) // 4}{kind}", got[b]), values, within if kind == "f" else 0) for b, (kind, values) in want.items())
    add_compute(name, bound, groups, check)


def add_compute(name: str, bound: Callable[[bool], list[Bound]], groups: tuple[int, int, int], check: Callable[[dict[int, bytes], bool], int]) -> None:
    both = bound(False), bound(True)
    CASES.append(Case(name, corpus[name], lambda made, std: Compute(made[f"{name}.spv"], both[std], groups), check))


Input = tuple[list[float], list[float], list[float]]                        # at the picture's upper left corner, and what is added on the way to its right and to its lower edge


def whole_picture(inputs: list[Input]) -> str:
    members = "".join(f"    @location({k}) v{k}: {WGSL[len(a)]},\n" for k, (a, _, _) in enumerate(inputs))
    num = lambda v: "vec%d<f32>(%s)" % (len(v), ", ".join(f"{x:.9f}" for x in v)) if len(v) > 1 else f"{v[0]:.9f}"
    lines = "".join(f"    o.v{k} = {num(a)} + {num(b)} * x + {num(c)} * y;\n" for k, (a, b, c) in enumerate(inputs))
    return f"struct Out {{\n    @builtin(position) at: vec4<f32>,\n{members}}};\n@vertex fn v(@builtin(vertex_index) i: u32) -> Out {{\n    let x = f32((i << 1u) & 2u);\n    let y = f32(i & 2u);\n    var o: Out;\n    " \
           f"o.at = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.5, 1.0);\n{lines}    return o;\n}}\n"


def inputs_at(inputs: list[Input], x: float, y: float) -> list[list[float]]:
    return [[p + q * x / W + r * y / H for p, q, r in zip(*i)] for i in inputs]


def fragment(name: str, inputs: list[Input], want: Callable[..., list[float] | None], bound: Callable[[bool], list[Bound]] = lambda std: [], within: float = 2e-5, stage: str = "", **more) -> None:
    """`want` gets the inputs at the middle of a pixel and says what colour the shader makes of them, or None where it throws the pixel away"""
    other = f"{name}_v{len(CASES)}"
    both = bound(False), bound(True)

    def check(got: dict[int, bytes], std: bool) -> int:
        seen, n = struct.unpack(f"<{4 * W * H}f", got[-1]), 0
        for y in range(H):
            for x in range(W):
                n += near(f"{name} at ({x}, {y})", seen[4 * (y * W + x):4 * (y * W + x) + 4], want(*inputs_at(inputs, x + .5, y + .5)) or [0.0] * 4, within)
        return n
    push = more.pop("push", None)
    CASES.append(Case(name, corpus[name], lambda made, std: Draw(made[f"{other}.spv"], made[f"{name}.spv"], (W, H), both[std], format=RGBA32F, push=push(std) if push else b"", push_stages=FRAGMENT if push else 0, **more), check,
                      {other: stage or whole_picture(inputs)}))


Corner = tuple[list[float], list[float]]                                    # where in clip space, and what goes on to the pixels


def filled(triangles: list[list[Corner]], flat: tuple[int, ...] = ()) -> list[tuple[str, list[float] | None]]:
    """For each pixel "in", "out" or "edge", with what the last triangle over it has there"""
    out: list[tuple[str, list[float] | None]] = [("out", None)] * (W * H)
    for corners in triangles:
        at = [((c[0] / c[3] + 1) / 2 * W, (c[1] / c[3] + 1) / 2 * H) for c, _ in corners]
        (ax, ay), (bx, by), (cx, cy) = at
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-9:
            continue
        for k in range(W * H):
            x, y = k % W + .5, k // W + .5
            parts = [((x2 - x1) * (y - y1) - (x - x1) * (y2 - y1)) / area for (x1, y1), (x2, y2) in ((at[1], at[2]), (at[2], at[0]), (at[0], at[1]))]
            sides = [math.dist(at[1], at[2]), math.dist(at[2], at[0]), math.dist(at[0], at[1])]
            nearest = min(p * abs(area) / side for p, side in zip(parts, sides))                    # in pixels, below 0 outside
            if nearest < -.02:
                continue
            if nearest < .02:
                out[k] = ("edge", None)
                continue
            shares = [p / c[3] for p, (c, _) in zip(parts, corners)]
            total = sum(shares)
            values = [sum(s * v[i] for s, (_, v) in zip(shares, corners)) / total for i in range(len(corners[0][1]))]
            out[k] = ("in", [corners[0][1][i] if i in flat else v for i, v in enumerate(values)])
    return out


def vertex(name: str, stage: str, triangles: Callable[[], list[list[Corner]]], bound: Callable[[bool], list[Bound]] = lambda std: [], flat: tuple[int, ...] = (), within: float = 1e-4, at_least: int = 60, push=None, **more) -> None:
    """`stage` is a fragment shader that writes what it gets, up to four numbers"""
    other = f"{name}_f"

    def check(got: dict[int, bytes], std: bool) -> int:
        seen, inside, outside = struct.unpack(f"<{4 * W * H}f", got[-1]), 0, 0
        for k, (what, values) in enumerate(filled(triangles(), flat)):
            pixel = seen[4 * k:4 * k + 4]
            if what == "in":
                inside += 1
                near(f"{name} at ({k % W}, {k // W})", pixel, (values + [1.0] * 4)[:4], within)
            elif what == "out":
                outside += 1
                assert pixel == (0.0,) * 4, f"{name} at ({k % W}, {k // W}): nothing is there, but it's {pixel}"
        assert inside >= at_least and inside + outside > .7 * W * H, f"{name}: {inside} pixels inside, {outside} outside: the case says little"
        return 4 * (inside + outside)
    CASES.append(Case(name, corpus[name], lambda made, std: Draw(made[f"{name}.spv"], made[f"{other}.spv"], (W, H), bound(std), format=RGBA32F, push=push(std) if push else b"", push_stages=VERTEX if push else 0, **more), check, {other: stage}))


def pixels_of(*inputs: str) -> str:
    """The fragment stage for `vertex`: its inputs, as `name: type`, and last what it answers"""
    *inputs, answer = inputs
    return "@fragment fn f(" + ", ".join(f"{'@interpolate(flat) ' * ('32' in i.split(':')[1] and 'f32' not in i)}@location({k}) {i}" for k, i in enumerate(inputs)) + f") -> @location(0) vec4<f32> {{ return vec4<f32>({answer}); }}\n"


rng = random.Random(22)
some = lambda n, low=-10.0, high=10.0: [struct.unpack("f", struct.pack("f", rng.uniform(low, high)))[0] for _ in range(n)]

# --- Compute


def compute_cases() -> None:
    v = some(100)
    compute(short["c01"], lambda std: [Bound(0, UNIFORM, block([2.5, -1.25], std)), Bound(1, STORAGE, words("f", v))], (2, 1, 1), {1: ("f", [x * 2.5 - 1.25 for x in v])})

    n = [rng.randrange(1 << 32) for _ in range(150)]
    sums = []
    for i, x in enumerate(n):
        sums.append((x + (sums[-1] if i % 64 else 0)) & 0xffffffff)
    compute(short["c02"], lambda std: [Bound(0, STORAGE, words("I", n))], (3, 1, 1), {0: ("I", sums)})

    n = [rng.randrange(1 << 32) for _ in range(1000)]
    compute(short["c03"], lambda std: [Bound(0, STORAGE, words("I", n)), Bound(1, STORAGE, words("I", [7] * 256))], (16, 1, 1), {1: ("I", [7 + sum(x & 255 == b for x in n) for b in range(256)])})

    a, b = [.1, .9, .4, 1.0], [.8, .2, .5, .5]
    want = [round(255 * c) for y in range(11) for x in range(21) for c in mix(a, b, (x / 21 + y / 11) * .5)]
    compute_image(short["c04"], lambda std: [Bound(0, UNIFORM, block([a, b], std)), Bound(1, STORAGE_IMAGE, bytes(4 * 21 * 11), RGBA8, (21, 11))], (3, 2, 1), 1, want, 1, "B")

    source, texels = texture()
    texel = lambda x, y: texels[0][clamp(y, 0, TH - 1) * TW + clamp(x, 0, TW - 1)]
    want = [sum(dot(texel(x + i, y + j), [.2126, .7152, .0722]) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9 for y in range(TH) for x in range(TW)]
    compute_image(short["c05"], lambda std: [Bound(0, SAMPLED, source.data, RGBA8, (TW, TH)), Bound(1, STORAGE_IMAGE, bytes(4 * TW * TH), R32F, (TW, TH))], (2, 1, 1), 1, want, 1e-5, "f")

    for substeps in 7, 40:          # it's allowed 16
        v = some(4 * 45)
        want = [w for k in range(45) for p in [v[4 * k:4 * k + 4]] for w in (p[0] + p[2] * .125 * min(substeps, 16), p[1] + p[3] * .125 * min(substeps, 16), p[2] * .98 ** 4, p[3] * .98 ** 4)]
        compute(short["c06"], lambda std: [Bound(0, UNIFORM, block([.125, substeps], std)), Bound(1, STORAGE, words("f", v))], (2, 1, 1), {1: ("f", want)})

    wrap = lambda x: (x + (1 << 31)) % (1 << 32) - (1 << 31)
    for div_i, div_u, shift, f in (3, 5, 3, 100.75), (0, 0, 37, -3e9), (-1, 1, 31, 5e9):
        quotient = lambda a: a if div_i == 0 else int(a / div_i)
        whole_i, whole_u = int(clamp(f, -(1 << 31), (1 << 31) - 1)), int(clamp(f, 0, (1 << 32) - 1))
        signed = [wrap((quotient(a) + (0 if div_i == 0 else a - div_i * quotient(a))) ^ whole_i) for a in range(-32, 32)]
        unsigned = [((k // div_u if div_u else k) + ((k << (shift & 31) & 0xffffffff) ^ (k >> (shift & 31))) & 0xffffffff) | whole_u for k in range(64)]
        compute(short["c07"], lambda std: [Bound(0, UNIFORM, block([div_i, div_u, shift, f], std)), Bound(1, STORAGE, bytes(512))], (1, 1, 1), {1: ("I", [s & 0xffffffff for s in signed] + unsigned)})

    m4, m3, v = [some(4, -2, 2) for _ in range(4)], [[1.0, .5, 0.0], [0.0, 2.0, .25], [.5, 0.0, 1.5]], some(4 * 70)
    det = sum(m3[0][i] * (m3[1][(i + 1) % 3] * m3[2][(i + 2) % 3] - m3[1][(i + 2) % 3] * m3[2][(i + 1) % 3]) for i in range(3))
    want = [x * det for k in range(70) if k // 8 < 16 for x in ([dot(column, v[4 * k:4 * k + 4]) for column in m4])]
    compute(short["c08"], lambda std: [Bound(0, UNIFORM, block([("m", m4), ("m", m3)], std)), Bound(1, STORAGE, words("f", v))], (1, 2, 1), {1: ("f", want)}, 3e-5)

    n = [rng.randrange(1 << 32) for _ in range(500)]
    compute(short["c09"], lambda std: [Bound(0, STORAGE, words("I", n)), Bound(1, STORAGE, words("I", [5]))], (8, 1, 1), {1: ("I", [max(n)])})

    color = [.25, 1.5, .75, .6]
    r, g, b, a = (round(255 * clamp(c, 0, 1)) for c in color)
    compute_image(short["c10"], lambda std: [Bound(0, UNIFORM, block([color[:3], color[3]], std)), Bound(1, STORAGE_IMAGE, bytes(4 * 13 * 9), R32UI, (13, 9))], (2, 2, 1), 1, [a << 24 | r << 16 | g << 8 | b] * (13 * 9), 0, "I")


def compute_image(name: str, bound, groups, binding: int, want: list, within: float, kind: str) -> None:
    def check(got: dict[int, bytes], std: bool) -> int:
        have = struct.unpack(f"<{len(got[binding]) // struct.calcsize(kind)}{kind}", got[binding])
        assert len(have) == len(want) and all(abs(x - y) <= within for x, y in zip(have, want)), f"{name}: another image"
        return len(want)
    add_compute(name, bound, groups, check)


# --- Fragments

UV: Input = ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0])


def fragment_cases() -> None:
    ink: Input = ([.1, .2, .3, .4], [.8, .1, -.2, .5], [0.0, .6, .3, .1])
    tint, opacity = [.9, .5, 1.0, .8], .75
    fragment(short["f01"], [ink], lambda c: mul(mul(c, tint), opacity), lambda std: [Bound(0, UNIFORM, block([tint, opacity], std))])

    picture, texels = texture()
    linear = Bound(2, SAMPLER, format=1)
    # 1/256 of a texel is what a device may be off, and neighbours differ by up to 80/255
    fragment(short["f02"], [UV], lambda uv: (lambda c: [x * 1.5 / (1 + x * 1.5) for x in c[:3]] + [c[3]])(sample(texels, add(mul(uv, [1.25, .5]), [-.1, .3]))),
             lambda std: [Bound(0, UNIFORM, block([[1.25, .5], [-.1, .3], 1.5], std)), picture, linear], 4e-3)
    fragment(short["f04"], [UV], lambda uv: (lambda c: c if c[3] >= .45 else None)(sample(texels, uv)), lambda std: [Bound(0, UNIFORM, block([.45], std)), picture, linear], 4e-3)

    levels, texels3 = texture(3)
    for lod in 0, 1, 2:
        fragment(short["f09"], [UV], lambda uv, lod=lod: mul([sum(c) for c in zip(*(sample(texels3, add(uv, [i / TW, j / TH]), lod) for i in range(-2, 3) for j in range(-2, 3)))], 1 / 25),
                 lambda std: [Bound(0, UNIFORM, block([[1 / TW, 1 / TH], float(lod)], std)), levels, linear], 4e-3)
    for level in -3, 1, 9:
        at = clamp(level, 0, 2)
        fragment(short["f11"], [UV], lambda uv, at=at: texels3[at][int(uv[1] * (TH >> at)) * (TW >> at) + int(uv[0] * (TW >> at))], lambda std: [Bound(0, UNIFORM, block([level], std)), levels], 1e-3)

    lit = {"light": [.3, .8, .5], "front": [.9, .3, .2], "back": [.2, .3, .9]}

    def two_sided(is_front: bool):
        def want(n: list[float], view: list[float]) -> list[float]:
            n = mul(normalize(n), 1 if is_front else -1)
            v, l = normalize(view), normalize(lit["light"])
            i = mul(l, -1)
            mirrored = sub(i, mul(n, 2 * dot(n, i)))
            spec = max(dot(mirrored, v), 0) ** 8.0
            return [c * (.15 + max(dot(n, l), 0)) + spec * .3 for c in lit["front" if is_front else "back"]] + [1.0]
        return want
    around: list[Input] = [([-.5, -.4, .7], [1.1, 0.0, 0.0], [0.0, .9, 0.0]), ([.1, .2, 1.0], [-.3, 0.0, .2], [0.0, .5, 0.0])]
    for is_front in False, True:    # seen from the front, corners go round against the clock
        stage = whole_picture(around)
        stage = stage if not is_front else stage.replace("(i << 1u) & 2u", "i & 2u").replace("let y = f32(i & 2u)", "let y = f32((i << 1u) & 2u)")
        fragment(short["f06"], around, two_sided(is_front), lambda std: [Bound(0, UNIFORM, block([lit["light"], 8.0, lit["front"], lit["back"]], std))], stage=stage)

    ground, line = [.1, .1, .2, 1.0], [.9, .8, .3, .7]

    def grid(uv: list[float]) -> list[float]:
        s, wide = mul(uv, 5.3), [5.3 / W, 5.3 / H]
        cell = [abs((x - .5) % 1.0 - .5) / f for x, f in zip(s, wide)]
        return mix(ground, line, 1 - clamp(min(cell) - .6, 0, 1))
    fragment(short["f07"], [UV], grid, lambda std: [Bound(0, UNIFORM, block([5.3, .6, ground, line], std))], 2e-4)

    # One triangle for each material, on a quarter of the picture
    stage = """struct Out { @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) id: u32 };
@vertex fn v(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Out {
    let x = f32(i & 1u);
    let y = f32(i >> 1u);
    var o: Out;
    o.at = vec4<f32>((x + f32(n)) * 0.5 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>((x + f32(n)) * 0.25, y);
    o.id = n;
    return o;
}
"""
    fragment(short["f08"], [UV], lambda uv: [[uv[0], .2, .3, 1.0], [uv[0], .2, .3, 1.0], [.2, uv[1], .8, 1.0], [.5, .5, .5, 1.0]][int(uv[0] * 4)], stage=stage, strip=True, vertices=4, instances=4)

    lights = [([1.0, 2.0, 2.0, 3.0], [1.0, .8, .6, 2.0]), ([-2.0, .5, 1.0, .05], [.2, .4, 1.0, 5.0]), ([.5, -1.0, .8, 1.5], [.3, 1.0, .3, 1.0]), ([0.0, 0.0, 4.0, 8.0], [.5, .5, .5, .7])]
    eye, rough = [.2, .1, 3.0], .35

    def pbr(at: list[float], n: list[float], albedo: list[float]) -> list[float]:
        n, v, alpha, total = normalize(n), normalize(sub(eye, at)), max(rough * rough, .04), mul(albedo, .05)
        for place, color in lights:
            way = sub(place[:3], at)
            far = max(length(way), .01)
            l = mul(way, 1 / far)
            h = normalize(add(l, v))
            d = max(dot(n, h), 0) ** 2 * (alpha * alpha - 1) + 1
            spec = alpha * alpha / (3.14159265 * d * d + .0001) * .25
            total = add(total, [(a + spec) * c * color[3] * max(dot(n, l), 0) * math.exp(-far / max(place[3], .1)) for a, c in zip(albedo, color)])
        return [clamp(c, 0, 1) for c in total] + [1.0]
    fragment(short["f10"], [([-1.5, -1.0, 0.0], [3.0, 0.0, .2], [0.0, 2.0, -.1]), ([-.3, -.2, 1.0], [.6, 0.0, 0.0], [0.0, .5, 0.0]), ([.1, .8, .2], [.8, -.6, 0.0], [0.0, 0.0, .5])], pbr,
             lambda std: [Bound(0, UNIFORM, block([("a", [("s", [a, b]) for a, b in lights]), eye, rough], std))], 1e-4)

    size, corner, sigma, fill, shade = [14.0, 8.0], 2.5, 3.0, [.2, .5, .9, .9], [0.0, .1, .2, .6]

    def shadowed(p: list[float]) -> list[float]:
        q = [abs(x) - s / 2 + corner for x, s in zip(p, size)]
        d = length([max(x, 0) for x in q]) + min(max(q), 0) - corner
        a, s = (1 - smoothstep(-.5, .5, d)) * 1.0, math.exp(-max(d, 0) / max(sigma, 1)) * shade[3]
        return add(mul(fill[:3], a) + [a], mul(mul(shade[:3], s) + [s], 1 - a))
    fragment(short["f12"], [([-12.0, -8.0], [24.0, 0.0], [0.0, 16.0])], shadowed, push=lambda std: block([size, corner, sigma, fill, shade], std))

    # Twice over itself, the second time moved: the one that is further away has to win
    moved = whole_picture([UV]).replace("@builtin(vertex_index) i: u32", "@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32").replace("return o", "o.v0 = o.v0 + vec2<f32>(f32(n) * 0.3, 0.0);\n    return o")
    toward = normalize([.4, .7, .6])

    def sphere(uv: list[float]) -> list[float] | None:
        best = None
        for shift in 0, .3:
            p = [(uv[0] + shift) * 2 - 1, uv[1] * 2 - 1]
            if dot(p, p) <= 1:
                z = math.sqrt(1 - dot(p, p))
                if best is None or .5 - z * .25 >= best[0]:
                    best = .5 - z * .25, mul([.2, .6, .9], max(dot([*p, z], toward), .1)) + [1.0]
        return best and best[1]
    fragment(short["f05"], [UV], sphere, stage=moved, depth=True, instances=2, within=1e-4)

    # Text on colour, with two colours for blending, and twice over itself
    name, inputs = short["f03"], [UV, ([.9, .1, .3, .9], [-.4, .5, 0.0, -.2], [0.0, .2, .5, 0.0])]

    def check(got: dict[int, bytes], std: bool) -> int:
        for k in range(W * H):
            uv, ink = inputs_at(inputs, k % W + .5, k // W + .5)
            cover = mul(sample(texels, uv)[:3], ink[3])
            first, second = mul(ink[:3], cover) + [max(cover)], cover + [max(cover)]
            want = [round(255 * (a + a * (1 - b))) for a, b in zip(first, second)]
            b, g, r, a = got[-1][4 * k:4 * k + 4]
            assert all(abs(x - y) <= 2 for x, y in zip((r, g, b, a), want)), f"{name} at ({k % W}, {k // W}): {(r, g, b, a)}, and should be {want}"
        return 4 * W * H
    CASES.append(Case(name, corpus[name], lambda made, std: Draw(made[f"{name}_v.spv"], made[f"{name}.spv"], (W, H), [Bound(0, SAMPLED, picture.data, RGBA8, (TW, TH)), Bound(1, SAMPLER, format=1)], format=BGRA8, blend=TWO_COLORS, instances=2), check,
                      {f"{name}_v": whole_picture(inputs)}))


# --- Vertices

STRIP = lambda corners: [[corners[k], corners[k + 1], corners[k + 2]] for k in range(len(corners) - 2)]
PERSPECTIVE = [[1.1, .1, 0.0, .1], [.05, 1.3, .1, -.15], [.1, -.2, .4, .3], [.1, -.1, .5, 1.4]]                    # columns


def vertex_cases() -> None:
    vertex(short["v01"], pixels_of("uv: vec2<f32>", "uv, 0.25, 1.0"), lambda: [[([px * 2 - 1, 1 - py * 2, 0, 1], [px, py, .25]) for px, py in ((0, 0), (2, 0), (0, 2))]], at_least=W * H)

    rect, view, tint = [3.25, 2.5, 9.0, 8.0], [float(W), float(H)], [.1, .2, .3, .4]
    quads = [t for iid in range(4) for t in STRIP([([(rect[0] + x * rect[2] + 2 * iid) / W * 2 - 1, -((rect[1] + y * rect[3]) / H * 2 - 1), 0, 1], [x, y, 4.321]) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))])]
    vertex(short["v02"], pixels_of("uv: vec2<f32>", "c: vec4<f32>", "uv, dot(c, vec4<f32>(1.0, 10.0, 0.7, 5.0275)), 1.0"), lambda: quads, push=lambda std: block([rect, view, tint], std), strip=True, vertices=4, instances=4)

    turn, corners = [[.8, .1, 0.0], [-.1, .9, .3], [.2, -.3, 1.0]], [([some(2, -1, 1) + some(1, -.5, .5), some(3, .2, 1), some(2, 0, 1)]) for _ in range(3)]
    corners[0][0][:2], corners[1][0][:2], corners[2][0][:2] = [-.9, -.8], [.9, -.6], [-.2, .9]
    vertex(short["v03"], pixels_of("n: vec3<f32>", "uv: vec2<f32>", "n.xy, uv"), lambda: [[(apply(PERSPECTIVE, p + [1.0]), normalize(apply(turn, n))[:2] + uv) for p, n, uv in corners]],
           lambda std: [Bound(0, UNIFORM, block([("m", PERSPECTIVE), ("m", turn), [1.0, 2.0, 3.0], .5], std))], buffers=[(32, False, b"".join(words("f", p + n + uv) for p, n, uv in corners))],
           attributes=[(0, 0, RGB32F, 0), (1, 0, RGB32F, 12), (2, 0, RG32F, 24)])

    sprites = [([2.0, 3.0, 7.5, 6.0], [.1, .2, .9, .6], 5, 0), ([11.0, 1.5, 6.0, 12.0], [.5, 0.0, 0.0, 1.0], 77, 1), ([6.0, 7.0, 9.0, 7.25], [0.0, 0.0, .25, .25], 3, 2)]
    unit = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    vertex(short["v04"], pixels_of("uv: vec2<f32>", "t: u32", "uv, f32(t), 1.0"),
           lambda: [t for place, uv, tex, _ in sprites for t in STRIP([([(place[0] + x * place[2]) / W * 2 - 1, -((place[1] + y * place[3]) / H * 2 - 1), 0, 1], mix(uv[:2], uv[2:], [x, y]) + [float(tex)]) for x, y in unit])],
           lambda std: [Bound(0, UNIFORM, block([[1 / W, 1 / H]], std)), Bound(1, STORAGE, b"".join(block([p, uv, t, k], std) for p, uv, t, k in sprites))], flat=(2,),
           buffers=[(8, False, b"".join(words("f", u) for u in unit))], attributes=[(0, 0, RG32F, 0)], strip=True, vertices=4, instances=3)

    bones = [[[1 + .02 * k, .03 * k, 0.0, 0.0], [-.02 * k, 1.0, .01 * k, 0.0], [0.0, 0.0, 1.0, 0.0], [.01 * k, -.015 * k, .02 * k, 1.0]] for k in range(16)]
    skin = [(p, n, [(3 * k + i * 5) % 16 for i in range(4)], [.4, .3, .2, .1]) for k, (p, n, _) in enumerate(corners)]
    skin[2][2][3] = 60000         # there are only 16 bones, and the last one stands in

    def skinned() -> list[list[Corner]]:
        out = []
        for p, n, joints, weights in skin:
            at, normal = [0.0] * 4, [0.0] * 4
            for j, w in zip(joints, weights):
                at, normal = add(at, mul(apply(bones[min(j, 15)], p + [1.0]), w)), add(normal, mul(apply(bones[min(j, 15)], n + [0.0]), w))
            out.append((apply(PERSPECTIVE, at[:3] + [1.0]), normalize(normal[:3])))
        return [out]
    vertex(short["v05"], pixels_of("n: vec3<f32>", "n, 1.0"), skinned, lambda std: [Bound(0, UNIFORM, block([("m", PERSPECTIVE), ("a", [("m", b) for b in bones])], std))],
           buffers=[(48, False, b"".join(words("f", p + n) + words("H", j) + words("f", w) for p, n, j, w in skin))], attributes=[(0, 0, RGB32F, 0), (1, 0, RGB32F, 12), (2, 0, RGBA16UI, 24), (3, 0, RGBA32F, 32)])

    p = [[-.8, -.6], [-.3, 1.3], [.4, -1.2], [.85, .7]]

    def ribbon() -> list[list[Corner]]:
        out = []
        for vid in range(18):
            t, side = min((vid >> 1) / 8, 1), 1.0 if vid & 1 else -1.0
            u = 1 - t
            at = [a * u ** 3 + b * 3 * u * u * t + c * 3 * u * t * t + d * t ** 3 for a, b, c, d in zip(*p)]
            along = normalize([(b - a) * 3 * u * u + (c - b) * 6 * u * t + (d - c) * 3 * t * t for a, b, c, d in zip(*p)])
            out.append(([at[0] - along[1] * side * .3, at[1] + along[0] * side * .3, 0, 1], [t, side]))
        return STRIP(out)
    vertex(short["v06"], pixels_of("t: f32", "s: f32", "t, s, 1.0, 1.0"), ribbon, lambda std: [Bound(0, UNIFORM, block([*p, .3, 8], std))], strip=True, vertices=18)

    glyphs = [([x, y], [.1 * k, .2 + .1 * k], [.1, .3 * k, .5, 1.0], -7) for k, (x, y) in enumerate(((2.0, 1.0), (20.0, 3.0), (5.0, 14.0)))]
    vertex(short["v07"], pixels_of("uv: vec2<f32>", "c: vec4<f32>", "k: i32", "uv, c.g, f32(k)"), lambda: [[([(q[0] + .375) / W * 2 - 1, -(q[1] / H * 2 - 1), 0, 1], uv + [c[1], float(k)]) for q, uv, c, k in glyphs]],
           push=lambda std: block([[1 / W, 1 / H], .375, 0.0], std), buffers=[(36, False, b"".join(words("f", q + uv + c) + words("h", [k, 0]) for q, uv, c, k in glyphs))],
           attributes=[(0, 0, RG32F, 0), (1, 0, RG32F, 8), (2, 0, RGBA32F, 16), (3, 0, RG16I, 32)])

    lattice, camera = [([x * 3.0, z * 3.0]) for z in range(2) for x in range(8)], [[.09, 0.0, 0.0, .01], [0.0, .35, 0.0, .02], [.05, -.25, .1, .05], [-.95, .5, .2, 1.1]]
    order = [k for x in range(7) for k in (x, x + 8, x + 1, x + 1, x + 8, x + 9)]

    def terrain() -> list[list[Corner]]:
        corners = []
        for k in order:
            x, z = lattice[k]
            h = (math.sin(x * .25 + .7) + math.cos(z * .25 - .35)) * .5 * 1.5 * .8
            corners.append((apply(camera, [x, h, z, 1.0]), [clamp((h + 1.5) / 3, 0, 1)]))
        return [corners[k:k + 3] for k in range(0, len(corners), 3)]
    vertex(short["v08"], pixels_of("h: f32", "h, 1.0, 1.0, 1.0"), terrain, lambda std: [Bound(0, UNIFORM, block([("m", camera), .7, .8], std))], vertices=len(order), buffers=[(8, False, b"".join(words("f", lattice[k]) for k in order))],
           attributes=[(0, 0, RG32F, 0)], at_least=40)


def main() -> int:
    if gpu.missing():
        print(f"WP-SHD-22 corpus SKIPPED: {gpu.missing()} is not here")
        return 0
    compute_cases()
    fragment_cases()
    vertex_cases()
    assert {c.name for c in CASES} == set(corpus) and len(corpus) == 30, set(corpus) ^ {c.name for c in CASES}
    texts = {}
    for c in CASES:
        texts |= {c.name: c.text, **c.more}
    jobs, checks = [], []
    for std in False, True:
        made = gpu.compile(texts, "--target=spirv16", f"--layout={'std' if std else 'scalar'}")
        for c in CASES:
            jobs.append(c.job(made, std))
            checks.append((c, std))
    numbers, wrong = 0, []
    for (c, std), got in zip(checks, gpu.run(jobs)):
        try:
            numbers += c.check(got, std)
        except AssertionError as why:
            wrong.append(f"{'std' if std else 'scalar'}: {why}")
    assert not wrong, "\n".join(wrong)
    print(f"WP-SHD-22 corpus PASS (AT-SHD-13): {len(corpus)} vertex, fragment and compute shaders on lavapipe in both layouts, {len(jobs)} runs, {numbers:,} numbers as calculated here, the validation layer is silent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
