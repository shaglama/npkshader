"""Random NpkSL expressions of constants with the value each must fold to, worked out here from the language's rules and
Python's arithmetic, not with anything of the compiler's. `LEFT` is an expression the folder must leave alone."""

from __future__ import annotations

import math
import random
import struct

LEFT = None
M32 = 0xFFFFFFFF
SCALARS = ("f32", "i32", "u32", "bool")


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def value(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def plain(b: int) -> bool:
    return (b >> 23 & 255) not in (0, 255) or b & 0x7FFFFFFF == 0


def rounded(x: float, may_be_zero: bool) -> int | None:
    """The nearest f32. `x` is the exact result or that of one operation on doubles, which rounds to the same f32."""
    try:
        b = bits(x)
    except OverflowError:
        return LEFT
    return b if plain(b) and (may_be_zero or b & 0x7FFFFFFF) else LEFT


def signed(v: int) -> int:
    return (v & M32) - ((v & 0x80000000) << 1)


def whole(b: int, how) -> int:
    return rounded(math.copysign(abs(how(value(b))), value(b)), True)


def pick(a: int, b: int, larger: bool) -> int | None:
    if (a | b) & 0x7FFFFFFF == 0 and a != b:
        return LEFT                                          # which zero is left to the GPU
    return (a if value(a) >= value(b) else b) if larger else (a if value(a) <= value(b) else b)


def f32_binary(op: str, a: int, b: int) -> int | None:
    x, y = value(a), value(b)
    if op == "+":
        return rounded(x + y, True)
    if op == "-":
        return rounded(x - y, True)
    if op == "*":
        return rounded(x * y, x == 0 or y == 0)
    return LEFT if y == 0 else rounded(x / y, x == 0)


def int_binary(op: str, kind: str, a: int, b: int) -> int:
    """`a` and `b` as Python integers of their type; section 2.2 says what `x / 0` and shifts by 32 or more give."""
    if op in ("/", "%"):
        q = a if b == 0 else abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
        v = q if op == "/" else (0 if b == 0 else a - b * q)
    else:
        v = {"+": a + b, "-": a - b, "*": a * b, "&": a & b, "|": a | b, "^": a ^ b, "<<": a << (b & 31), ">>": a >> (b & 31)}[op]
    return signed(v) if kind == "i32" else v & M32


class Maker:
    """Values are Python integers: an f32 as its bits, a bool as 0 or 1."""

    def __init__(self, seed: int, floats: bool) -> None:
        self.rng = random.Random(seed)
        self.floats = floats

    def literal(self, kind: str) -> tuple[str, int]:
        r = self.rng
        if kind == "bool":
            v = r.randrange(2)
            return ("false", "true")[v], v
        if kind == "i32":
            v = r.choice((0, 1, -1, 2, 7, -13, 31, 33, 1000, -65536, 2147483647, -2147483647, r.randrange(-10**6, 10**6)))
            return f"({v})" if v < 0 else str(v), v
        if kind == "u32":
            v = r.choice((0, 1, 2, 5, 31, 32, 255, 65535, 4294967295, 2147483648, r.randrange(10**9)))
            return f"{v}u", v
        text = r.choice(("0.0", "1.0", "0.5", "2.0", "0.1", "0.3", "3.0", "7.25", "1.5", "2.5", "1000.0", "16777216.0", "1.0e-7", "3.0e9", "2.5e30", "1.0e-30",
                         f"{r.uniform(0, 10):.6f}", f"{r.uniform(0, 1000):.3f}"))
        minus = r.random() < 0.3
        return (f"(-{text})" if minus else text), bits(-float(text) if minus else float(text))

    def scalar(self, kind: str, depth: int) -> tuple[str, int | None]:
        r = self.rng
        if depth == 0 or r.random() < 0.15:
            return self.literal(kind)
        sub = depth - 1
        way = r.random()
        if way < 0.12:                                                       # one of two values
            c, cv = self.scalar("bool", sub)
            (a, av), (b, bv) = self.scalar(kind, sub), self.scalar(kind, sub)
            return f"select({a}, {b}, {c})", LEFT if cv is LEFT else bv if cv else av
        if way < 0.2:                                                        # a component of a vector
            text, v = self.vector(kind, 3, sub)
            k = r.randrange(3)
            return f"{text}.{'xyz'[k]}", v[k] if None not in v else LEFT
        if kind == "bool":
            if r.random() < 0.25:
                a, av = self.scalar("bool", sub)
                return f"(!{a})", LEFT if av is LEFT else 1 - av
            if r.random() < 0.3:
                op = r.choice(("&&", "||", "==", "!="))
                (a, av), (b, bv) = self.scalar("bool", sub), self.scalar("bool", sub)
                if LEFT in (av, bv):
                    return f"({a} {op} {b})", LEFT
                return f"({a} {op} {b})", {"&&": av & bv, "||": av | bv, "==": int(av == bv), "!=": int(av != bv)}[op]
            what = r.choice(("f32", "i32", "u32") if self.floats else ("i32", "u32"))
            op = r.choice(("<", "<=", ">", ">=", "==", "!="))
            (a, av), (b, bv) = self.scalar(what, sub), self.scalar(what, sub)
            if LEFT in (av, bv):
                return f"({a} {op} {b})", LEFT
            x, y = (value(av), value(bv)) if what == "f32" else (av, bv)
            return f"({a} {op} {b})", int({"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y, "!=": x != y}[op])
        if way < 0.32:                                                       # a conversion
            what = r.choice([k for k in SCALARS if k != kind and (self.floats or k != "f32")])
            a, av = self.scalar(what, sub)
            text = f"{kind}({a})"
            if av is LEFT:
                return text, LEFT
            if kind == "f32":
                return text, rounded(float(av), True)
            if what != "f32":
                return text, signed(av) if kind == "i32" else av & M32
            x = value(av)
            low, high = (-2**31, 2**31) if kind == "i32" else (0, 2**32)
            if kind == "u32" and x < 0 and math.trunc(x) == 0:
                return text, 0
            # Out of range the pass before has put the limits in, and those fold.
            return text, 0 if math.isnan(x) else max(low, min(math.trunc(x), high - 1))
        if kind == "f32":
            if way < 0.55:
                fn = r.choice(("abs", "floor", "ceil", "trunc", "round", "sqrt", "sign", "saturate", "-", "sin", "exp2"))
                a, av = self.scalar("f32", sub)
                text = f"(-{a})" if fn == "-" else f"{fn}({a})"
                if av is LEFT or fn in ("sin", "exp2"):
                    return text, LEFT
                if fn == "-":
                    return text, av ^ 0x80000000
                if fn == "abs":
                    return text, av & 0x7FFFFFFF
                if fn == "sqrt":
                    return text, LEFT if value(av) < 0 else av if value(av) == 0 else rounded(math.sqrt(value(av)), False)
                if fn == "sign":
                    return text, LEFT if av == 0x80000000 else 0 if av == 0 else bits(math.copysign(1.0, value(av)))
                if fn == "saturate":
                    up = pick(av, 0, True)
                    return text, LEFT if up is LEFT else pick(up, bits(1.0), False)
                return text, whole(av, {"floor": math.floor, "ceil": math.ceil, "trunc": math.trunc, "round": round}[fn])
            if way < 0.7:
                fn = r.choice(("min", "max", "step", "clamp"))
                (a, av), (b, bv) = self.scalar("f32", sub), self.scalar("f32", sub)
                if fn == "clamp":
                    c, cv = self.scalar("f32", 0)
                    up = LEFT if LEFT in (av, bv) else pick(av, bv, True)
                    return f"clamp({a}, {b}, {c})", LEFT if up is LEFT else pick(up, cv, False)
                if LEFT in (av, bv):
                    return f"{fn}({a}, {b})", LEFT
                return f"{fn}({a}, {b})", bits(float(value(bv) >= value(av))) if fn == "step" else pick(av, bv, fn == "max")
            op = r.choice("+-*/")
            (a, av), (b, bv) = self.scalar("f32", sub), self.scalar("f32", sub)
            return f"({a} {op} {b})", LEFT if LEFT in (av, bv) else f32_binary(op, av, bv)
        if way < 0.45:
            fn = r.choice(("abs", "~", "sign", "-") if kind == "i32" else ("abs", "~"))
            a, av = self.scalar(kind, sub)
            text = f"({fn}{a})" if fn in "~-" else f"{fn}({a})"
            if av is LEFT:
                return text, LEFT
            v = {"abs": abs(av), "~": ~av, "sign": (av > 0) - (av < 0), "-": -av}[fn]
            return text, signed(v) if kind == "i32" else v & M32
        if way < 0.55:
            fn = r.choice(("min", "max", "clamp"))
            args = [self.scalar(kind, sub) for _ in range(3 if fn == "clamp" else 2)]
            v = [a[1] for a in args]
            text = f"{fn}({', '.join(a[0] for a in args)})"
            if LEFT in v:
                return text, LEFT
            return text, min(v) if fn == "min" else max(v) if fn == "max" else min(max(v[0], v[1]), v[2])
        op = r.choice(("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"))
        (a, av), (b, bv) = self.scalar(kind, sub), self.scalar("u32" if op in ("<<", ">>") else kind, sub)
        return f"({a} {op} {b})", LEFT if LEFT in (av, bv) else int_binary(op, kind, av, bv)

    def vector(self, kind: str, n: int, depth: int) -> tuple[str, list[int | None]]:
        r = self.rng
        if depth == 0 or r.random() < 0.4:
            if r.random() < 0.3:
                a, av = self.scalar(kind, 0)
                return f"vec{n}<{kind}>({a})", [av] * n
            parts = [self.scalar(kind, max(0, depth - 1)) for _ in range(n)]
            return f"vec{n}<{kind}>({', '.join(p[0] for p in parts)})", [p[1] for p in parts]
        if r.random() < 0.3:
            a, av = self.vector(kind, n, depth - 1)
            order = [r.randrange(n) for _ in range(n)]
            return a + "." + "".join("xyzw"[k] for k in order), [LEFT] * n if LEFT in av else [av[k] for k in order]
        if kind == "bool":
            a, av = self.vector("i32", n, depth - 1)
            b, bv = self.vector("i32", n, depth - 1)
            return f"({a} < {b})", [LEFT if LEFT in (x, y) else int(x < y) for x, y in zip(av, bv)]
        op = r.choice("+-*/") if kind == "f32" else r.choice(("+", "-", "*", "/", "%", "^"))
        a, av = self.vector(kind, n, depth - 1)
        if r.random() < 0.3 and op in "*/" and kind == "f32":
            b, one = self.scalar(kind, depth - 1)
            bv = [one] * n
        else:
            b, bv = self.vector(kind, n, depth - 1)
        each = [LEFT if LEFT in (x, y) else f32_binary(op, x, y) if kind == "f32" else int_binary(op, kind, x, y) for x, y in zip(av, bv)]
        return f"({a} {op} {b})", each

    def expression(self) -> tuple[str, str, list[int] | None]:
        """Type, text and words."""
        kind = self.rng.choice(SCALARS if self.floats else SCALARS[1:])
        if self.rng.random() < 0.3:
            n = self.rng.choice((2, 3, 4))
            text, v = self.vector(kind, n, 3)
            return f"vec{n}<{kind}>", text, LEFT if LEFT in v else [x & M32 for x in v]
        text, v = self.scalar(kind, 4)
        return kind, text, LEFT if v is LEFT else [v & M32]


def program(seed: int, count: int, floats: bool) -> tuple[str, list[list[int] | None]]:
    maker = Maker(seed, floats)
    lines, want = [], []
    for k in range(count):
        kind, text, words = maker.expression()
        lines.append(f"fn e{k}() -> {kind} {{ return {text}; }}\n")
        want.append(words)
    return "".join(lines) + "@compute @workgroup_size(1) fn cs() { }\n", want


# --- For the CPU -------------------------------------------------------------


def cpu_scalar(r: random.Random, depth: int) -> str:
    """Any f32 expression of constants a @gui_fragment may have. Its value is what q16_rt.npk says."""
    if depth == 0 or r.random() < 0.12:
        x = r.choice((r.uniform(-2, 2), r.uniform(-2, 2), r.uniform(-120, 120), r.uniform(-0.01, 0.01), float(r.randrange(-9, 10))))
        return f"(-{-x:.7f})" if x < 0 else f"{x:.7f}"
    d = depth - 1
    s = lambda: cpu_scalar(r, d)  # noqa: E731
    v = lambda n: f"vec{n}<f32>({', '.join(cpu_scalar(r, max(0, d - 1)) for _ in range(n))})"  # noqa: E731
    way, n = r.random(), r.choice((2, 3, 4))
    if way < 0.35:
        return f"({s()} {r.choice('+-**//%')} {s()})"
    if way < 0.6:
        fn = r.choice(("sin", "cos", "tan", "atan", "exp", "exp2", "log", "log2", "sqrt", "inverseSqrt", "floor", "ceil", "round", "trunc", "fract", "abs", "sign", "saturate"))
        return f"{fn}({s()})"
    if way < 0.72:
        fn = r.choice(("pow", "atan2", "min", "max", "step"))
        return f"{fn}({s()}, {s()})"
    if way < 0.8:
        fn = r.choice(("mix", "clamp", "smoothstep"))
        return f"{fn}({s()}, {s()}, {s()})"
    if way < 0.88:
        return r.choice((f"dot({v(n)}, {v(n)})", f"length({v(n)})", f"distance({v(n)}, {v(n)})", f"normalize({v(n)}).{'xyzw'[r.randrange(n)]}"))
    if way < 0.94:
        m = r.choice((2, 3))
        matrix = f"mat{m}x{n}<f32>({', '.join(v(n) for _ in range(m))})"
        if r.random() < 0.5:
            return f"({matrix} * {v(m)}).{'xyzw'[r.randrange(n)]}"
        return f"({v(n)} * {matrix}).{'xyzw'[r.randrange(m)]}"
    return r.choice((f"f32({r.choice(('i32', 'u32', 'bool'))}({s()}))", f"select({s()}, {s()}, {s()} < {s()})"))


def cpu_program(seed: int, count: int) -> str:
    """Shaders whose colour shows all 32 bits of a value, but for what multiplying by 256 pushes out of range."""
    r = random.Random(seed)
    return "".join(
        f"@gui_fragment\nfn v{seed}_{k}(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32) -> vec4<f32> {{\n"
        f"  let v = {cpu_scalar(r, 3)};\n  return vec4<f32>(fract(v * 256.0), fract(v), fract(v / 256.0), 1.0);\n}}\n" for k in range(count))
