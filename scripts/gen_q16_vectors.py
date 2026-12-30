#!/usr/bin/env python3
"""WP-SHD-33 (PORT-SHD-14, AT-SHD-25): Generates tests/golden/q16_rt_vectors.npk
from 80-digit exact rational / Decimal arithmetic (zero host libm dependency) and
prints exact Q2.30 LUT constants for src/rt/q16_rt.npk."""

from __future__ import annotations

import argparse
import decimal
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path
import random

getcontext().prec = 80
EPS = Decimal("1e-76")

TWO16 = 1 << 16
TWO30 = 1 << 30
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
N_VEC = 4112  # 4,096 sampled points + 16 explicit range-limit / zero / boundary points


def sat_i32(v: int) -> int:
    if v > I32_MAX:
        return I32_MAX
    if v < I32_MIN:
        return I32_MIN
    return v


def r_dec(d: Decimal) -> int:
    return int(d.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))


def r_frac_nearest(f: Fraction) -> int:
    # Exact round-to-nearest (half away from zero / half even — tolerance is <= 1 step anyway)
    num, den = f.numerator, f.denominator
    if num >= 0:
        q, r = divmod(num, den)
        if 2 * r > den or (2 * r == den and (q & 1)):
            q += 1
        return q
    q, r = divmod(-num, den)
    if 2 * r > den or (2 * r == den and (q & 1)):
        q += 1
    return -q


def dec_pi() -> Decimal:
    def atan_inv(n: int) -> Decimal:
        n2 = n * n
        term = Decimal(1) / Decimal(n)
        s = term
        k = 1
        while abs(term) > EPS:
            term = -term / n2
            s += term / (2 * k + 1)
            k += 1
        return s

    return Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))


PI = dec_pi()
TWO_PI = Decimal(2) * PI
HALF_PI = PI / Decimal(2)
LN2 = Decimal(2).ln()
LOG2_E = Decimal(1) / LN2


def dec_sin_small(x: Decimal) -> Decimal:
    x2 = x * x
    term = x
    s = term
    k = 1
    while abs(term) > EPS:
        term = -term * x2 / Decimal((2 * k) * (2 * k + 1))
        s += term
        k += 1
    return s


def dec_cos_small(x: Decimal) -> Decimal:
    x2 = x * x
    term = Decimal(1)
    s = term
    k = 1
    while abs(term) > EPS:
        term = -term * x2 / Decimal((2 * k - 1) * (2 * k))
        s += term
        k += 1
    return s


def dec_sin_cos(x: Decimal) -> tuple[Decimal, Decimal]:
    # Reduce x modulo 2*pi, then modulo pi/2 using exact 80-digit PI
    k = (x / HALF_PI).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
    r = x - k * HALF_PI
    ki = int(k) & 3
    s, c = dec_sin_small(r), dec_cos_small(r)
    if ki == 0:
        return s, c
    if ki == 1:
        return c, -s
    if ki == 2:
        return -s, -c
    return -c, s


def dec_atan_unit(u: Decimal) -> Decimal:
    # u in [0, 1]; triple half-angle reduction -> |v| < 0.125
    v = u
    scale = 1
    for _ in range(3):
        v = v / (Decimal(1) + (Decimal(1) + v * v).sqrt())
        scale *= 2
    v2 = v * v
    term = v
    s = term
    k = 1
    while abs(term) > EPS:
        term = -term * v2
        s += term / Decimal(2 * k + 1)
        k += 1
    return s * Decimal(scale)


def dec_atan2(y: Decimal, x: Decimal) -> Decimal:
    if x == 0 and y == 0:
        return Decimal(0)
    ax, ay = abs(x), abs(y)
    if ay <= ax:
        ang = dec_atan_unit(ay / ax)
    else:
        ang = HALF_PI - dec_atan_unit(ax / ay)
    if x < 0:
        ang = PI - ang
    if y < 0:
        ang = -ang
    return ang


def exact_f32_bits_to_q16(bits_s32: int) -> int:
    u = bits_s32 & 0xFFFFFFFF
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if exp == 255:
        if frac != 0:
            return 0  # NaN -> 0
        return I32_MIN if sign else I32_MAX
    if exp == 0:
        return 0  # 0 or subnormal (< 2^-126 << 2^-17)
    mant = (1 << 23) | frac
    e = exp - 127 - 23 + 16  # multiply by 2^e
    val = Fraction(mant << e, 1) if e >= 0 else Fraction(mant, 1 << (-e))
    if sign:
        val = -val
    return sat_i32(r_frac_nearest(val))


def exact_to_unorm8(x: int) -> int:
    if x <= 0:
        return 0
    if x >= TWO16:
        return 255
    return (x * 255 + 32768) >> 16


def build_vectors() -> dict[str, tuple[list[int], ...]]:
    rng = random.Random(0x51313631)  # Fixed deterministic seed ("Q161")

    def pad_to(vals: list[int], gen_fn) -> list[int]:
        out = list(vals)
        while len(out) < N_VEC:
            out.append(gen_fn())
        return out[:N_VEC]

    def pad_pairs(pairs: list[tuple[int, int]], gen_fn) -> list[tuple[int, int]]:
        out = list(pairs)
        while len(out) < N_VEC:
            out.append(gen_fn())
        return out[:N_VEC]

    # 1. mul (in-range + saturation + limits + zero)
    mul_b = [
        (0, 0), (0, I32_MAX), (I32_MIN, 0), (TWO16, TWO16),
        (-TWO16, TWO16), (-TWO16, -TWO16), (1, 1), (-1, 1),
        (32768, 32768), (I32_MAX, TWO16), (I32_MIN, TWO16), (I32_MIN, -TWO16),
        (I32_MAX, I32_MAX), (I32_MIN, I32_MIN), (I32_MAX, I32_MIN), (181 * TWO16, 181 * TWO16),
    ]
    def gen_mul():
        # Mix normal range (so product doesn't saturate) and wide range (tests saturation)
        if rng.random() < 0.75:
            a = rng.randint(-180 * TWO16, 180 * TWO16)
            b = rng.randint(-180 * TWO16, 180 * TWO16)
        else:
            a = rng.randint(I32_MIN, I32_MAX)
            b = rng.randint(I32_MIN, I32_MAX)
        return (a, b)
    mul_p = pad_pairs(mul_b, gen_mul)
    mul_a = [p[0] for p in mul_p]
    mul_b_l = [p[1] for p in mul_p]
    mul_e = [sat_i32(r_frac_nearest(Fraction(a * b, TWO16))) for a, b in mul_p]

    # 2. div (in-range + divide by 0 + limits)
    div_b = [
        (0, 0), (TWO16, 0), (-TWO16, 0), (I32_MAX, 0),
        (I32_MIN, 0), (0, TWO16), (TWO16, TWO16), (-TWO16, TWO16),
        (TWO16, -TWO16), (I32_MIN, -TWO16), (I32_MIN, TWO16), (I32_MAX, TWO16),
        (I32_MAX, 1), (I32_MIN, 1), (1, I32_MAX), (-1, I32_MAX),
    ]
    def gen_div():
        if rng.random() < 0.75:
            a = rng.randint(-1000 * TWO16, 1000 * TWO16)
            b = rng.randint(-200 * TWO16, 200 * TWO16)
            if b == 0:
                b = 1
        else:
            a = rng.randint(I32_MIN, I32_MAX)
            b = rng.randint(I32_MIN, I32_MAX)
        return (a, b)
    div_p = pad_pairs(div_b, gen_div)
    div_a = [p[0] for p in div_p]
    div_b_l = [p[1] for p in div_p]
    div_e = [
        (I32_MAX if a > 0 else (I32_MIN if a < 0 else 0))
        if b == 0
        else sat_i32(r_frac_nearest(Fraction(a * TWO16, b)))
        for a, b in div_p
    ]

    # 3. sqrt (0, negatives -> 0, small sub-1, powers of 4, I32_MAX)
    sqrt_b = [
        I32_MIN, -TWO16, -1, 0, 1, 2, 3, 4,
        16384, 32768, 65535, TWO16, 65537, 4 * TWO16, 10000 * TWO16, I32_MAX,
    ]
    def gen_sqrt():
        r = rng.random()
        if r < 0.1:
            return rng.randint(I32_MIN, 0)
        if r < 0.5:
            return rng.randint(1, 256 * TWO16)
        return rng.randint(1, I32_MAX)
    sqrt_in = pad_to(sqrt_b, gen_sqrt)
    sqrt_e = [
        0 if x <= 0 else sat_i32(r_dec((Decimal(x) / Decimal(TWO16)).sqrt() * Decimal(TWO16)))
        for x in sqrt_in
    ]

    # 4. inv_sqrt (0, negatives -> 0, 1 -> 256.0, 1.0 -> 1.0, I32_MAX)
    isqrt_in = list(sqrt_in)
    isqrt_e = [
        0 if x <= 0 else sat_i32(r_dec(Decimal(TWO16) / (Decimal(x) / Decimal(TWO16)).sqrt()))
        for x in isqrt_in
    ]

    # 5 & 6. sin & cos (full int32 range, including 0, ±pi/2, ±pi, ±2pi, INT32_MIN, INT32_MAX)
    trig_b = [
        I32_MIN, -32767 * TWO16, -1000 * TWO16, -411775, -205887, -102944, -1, 0,
        1, 102943, 102944, 205887, 411775, 1000 * TWO16, 32767 * TWO16, I32_MAX,
    ]
    def gen_trig():
        r = rng.random()
        if r < 0.4:
            return rng.randint(-8 * TWO16, 8 * TWO16)
        if r < 0.7:
            return rng.randint(-1024 * TWO16, 1024 * TWO16)
        return rng.randint(I32_MIN, I32_MAX)
    trig_in = pad_to(trig_b, gen_trig)
    sin_e: list[int] = []
    cos_e: list[int] = []
    for x in trig_in:
        s, c = dec_sin_cos(Decimal(x) / Decimal(TWO16))
        sin_e.append(sat_i32(r_dec(s * Decimal(TWO16))))
        cos_e.append(sat_i32(r_dec(c * Decimal(TWO16))))

    # 7. tan (in-range + near poles + saturation + full int32)
    tan_b = [
        I32_MIN, -102947, -102941, -102935, -51472, -1, 0, 1,
        51472, 102935, 102940, 102941, 102942, 102945, 102946, I32_MAX,
    ]
    def gen_tan():
        r = rng.random()
        if r < 0.6:
            return rng.randint(-100 * TWO16, 100 * TWO16)
        if r < 0.85:
            # Close to pi/2 pole without hitting exact saturation boundary ambiguity
            return rng.randint(102000, 102935) * (1 if rng.random() < 0.5 else -1)
        return rng.randint(I32_MIN, I32_MAX)
    tan_in = pad_to(tan_b, gen_tan)
    tan_e: list[int] = []
    for x in tan_in:
        s, c = dec_sin_cos(Decimal(x) / Decimal(TWO16))
        if c == 0:
            tan_e.append(I32_MAX if s > 0 else (I32_MIN if s < 0 else 0))
        else:
            q = (s / c) * Decimal(TWO16)
            if q > Decimal(I32_MAX):
                tan_e.append(I32_MAX)
            elif q < Decimal(I32_MIN):
                tan_e.append(I32_MIN)
            else:
                tan_e.append(sat_i32(r_dec(q)))

    # 8. atan (full int32 range)
    atan_b = [
        I32_MIN, -1000 * TWO16, -10 * TWO16, -TWO16, -32768, -1, 0, 1,
        32768, TWO16, 2 * TWO16, 10 * TWO16, 100 * TWO16, 1000 * TWO16, 32767 * TWO16, I32_MAX,
    ]
    def gen_atan():
        r = rng.random()
        if r < 0.5:
            return rng.randint(-4 * TWO16, 4 * TWO16)
        return rng.randint(I32_MIN, I32_MAX)
    atan_in = pad_to(atan_b, gen_atan)
    atan_e = [sat_i32(r_dec(dec_atan2(Decimal(x) / Decimal(TWO16), Decimal(1)) * Decimal(TWO16))) for x in atan_in]

    # 9. atan2 (all 4 quadrants + axes + 0,0 + INT32_MIN/MAX)
    atan2_b = [
        (0, 0), (0, TWO16), (0, -TWO16), (TWO16, 0),
        (-TWO16, 0), (TWO16, TWO16), (TWO16, -TWO16), (-TWO16, TWO16),
        (-TWO16, -TWO16), (1, I32_MAX), (-1, I32_MAX), (1, I32_MIN),
        (-1, I32_MIN), (I32_MIN, I32_MIN), (I32_MAX, I32_MAX), (I32_MIN, I32_MAX),
    ]
    def gen_atan2():
        if rng.random() < 0.5:
            return (rng.randint(-16 * TWO16, 16 * TWO16), rng.randint(-16 * TWO16, 16 * TWO16))
        return (rng.randint(I32_MIN, I32_MAX), rng.randint(I32_MIN, I32_MAX))
    atan2_p = pad_pairs(atan2_b, gen_atan2)
    atan2_y = [p[0] for p in atan2_p]
    atan2_x = [p[1] for p in atan2_p]
    atan2_e = [sat_i32(r_dec(dec_atan2(Decimal(y), Decimal(x)) * Decimal(TWO16))) for y, x in atan2_p]

    # 10. exp2 (in-range [-16, 14.999] + underflow + overflow)
    exp2_b = [
        I32_MIN, -100 * TWO16, -17 * TWO16, -16 * TWO16, -8 * TWO16, -TWO16, -32768, 0,
        1, 32768, TWO16, 4 * TWO16, 14 * TWO16, 15 * TWO16 - 1, 15 * TWO16, I32_MAX,
    ]
    def gen_exp2():
        r = rng.random()
        if r < 0.85:
            return rng.randint(-16 * TWO16, 15 * TWO16 - 256)
        return rng.randint(I32_MIN, I32_MAX)
    exp2_in = pad_to(exp2_b, gen_exp2)
    exp2_e: list[int] = []
    for x in exp2_in:
        if x >= 15 * TWO16:
            exp2_e.append(I32_MAX)
        elif x <= -18 * TWO16:
            exp2_e.append(0)
        else:
            val = ((Decimal(x) / Decimal(TWO16)) * LN2).exp() * Decimal(TWO16)
            exp2_e.append(sat_i32(r_dec(val)))

    # 11. log2 (<= 0 -> 0, positive full range 1..I32_MAX)
    log2_b = [
        I32_MIN, -TWO16, -1, 0, 1, 2, 16384, 32768,
        TWO16 - 1, TWO16, TWO16 + 1, 2 * TWO16, 100 * TWO16, 16384 * TWO16, 32767 * TWO16, I32_MAX,
    ]
    def gen_log2():
        r = rng.random()
        if r < 0.1:
            return rng.randint(I32_MIN, 0)
        if r < 0.5:
            return rng.randint(1, 32 * TWO16)
        return rng.randint(1, I32_MAX)
    log2_in = pad_to(log2_b, gen_log2)
    log2_e = [
        0 if x <= 0 else sat_i32(r_dec(((Decimal(x) / Decimal(TWO16)).ln() / LN2) * Decimal(TWO16)))
        for x in log2_in
    ]

    # 12. exp (in-range [-12, 10.39] + underflow + overflow)
    exp_b = [
        I32_MIN, -100 * TWO16, -12 * TWO16, -4 * TWO16, -TWO16, -1, 0, 1,
        32768, TWO16, 2 * TWO16, 5 * TWO16, 10 * TWO16, 681390, 11 * TWO16, I32_MAX,
    ]
    def gen_exp():
        r = rng.random()
        if r < 0.85:
            return rng.randint(-12 * TWO16, 681300)
        return rng.randint(I32_MIN, I32_MAX)
    exp_in = pad_to(exp_b, gen_exp)
    exp_e: list[int] = []
    for x in exp_in:
        if x >= 11 * TWO16:
            exp_e.append(I32_MAX)
        elif x <= -13 * TWO16:
            exp_e.append(0)
        else:
            val = (Decimal(x) / Decimal(TWO16)).exp() * Decimal(TWO16)
            exp_e.append(sat_i32(r_dec(val)))

    # 13. log (<= 0 -> 0, positive full range)
    log_in = list(log2_in)
    log_e = [
        0 if x <= 0 else sat_i32(r_dec((Decimal(x) / Decimal(TWO16)).ln() * Decimal(TWO16)))
        for x in log_in
    ]

    # 14. pow (domain pins x<=0 -> 0, x>0 y=0 -> 1.0, normal & saturating)
    pow_b = [
        (-TWO16, 2 * TWO16), (0, 0), (0, -TWO16), (0, TWO16),
        (TWO16, 0), (I32_MAX, 0), (1, 0), (2 * TWO16, 3 * TWO16),
        (4 * TWO16, 32768), (2 * TWO16, -TWO16), (10 * TWO16, 4 * TWO16), (2 * TWO16, 14 * TWO16),
        (2 * TWO16, 15 * TWO16), (2 * TWO16, -18 * TWO16), (TWO16, I32_MAX), (TWO16, I32_MIN),
    ]
    def gen_pow():
        r = rng.random()
        if r < 0.1:
            return (rng.randint(I32_MIN, 0), rng.randint(-8 * TWO16, 8 * TWO16))
        if r < 0.85:
            # Choose x, y so result is in-range (no saturation ambiguity near 32768)
            x = rng.randint(1, 256 * TWO16)
            y = rng.randint(-6 * TWO16, 6 * TWO16)
            # Filter out values right on the 32768 saturation cliff
            lx = (Decimal(x) / Decimal(TWO16)).ln()
            p = lx * (Decimal(y) / Decimal(TWO16))
            if p > Decimal("10.35"):
                y = int(Decimal("10.3") / lx * Decimal(TWO16)) if lx > 0 else y
            return (x, y)
        return (rng.randint(1, I32_MAX), rng.randint(-20 * TWO16, 20 * TWO16))
    pow_p = pad_pairs(pow_b, gen_pow)
    pow_a = [p[0] for p in pow_p]
    pow_b_l = [p[1] for p in pow_p]
    pow_e: list[int] = []
    for x, y in pow_p:
        if x <= 0:
            pow_e.append(0)
        elif y == 0:
            pow_e.append(TWO16)
        else:
            p = (Decimal(x) / Decimal(TWO16)).ln() * (Decimal(y) / Decimal(TWO16))
            if p > Decimal("11"):
                pow_e.append(I32_MAX)
            elif p < Decimal("-13"):
                pow_e.append(0)
            else:
                pow_e.append(sat_i32(r_dec(p.exp() * Decimal(TWO16))))

    # 15. to_unorm8 (clamped [0, 1] -> [0, 255])
    u8_b = [
        I32_MIN, -TWO16, -1, 0, 1, 128, 129, 256,
        32768, 65407, 65408, 65535, TWO16, TWO16 + 1, 2 * TWO16, I32_MAX,
    ]
    def gen_u8():
        r = rng.random()
        if r < 0.85:
            return rng.randint(0, TWO16)
        return rng.randint(I32_MIN, I32_MAX)
    u8_in = pad_to(u8_b, gen_u8)
    u8_e = [exact_to_unorm8(x) for x in u8_in]

    # 16. from_f32_bits_clamped (NaN, ±Inf, ±0, subnormals, exact values, ±32768, overflow)
    def u2s(u: int) -> int:
        return u - (1 << 32) if u >= (1 << 31) else u
    f32_b = [
        u2s(0x00000000), u2s(0x80000000), u2s(0x00000001), u2s(0x007FFFFF),
        u2s(0x3F800000), u2s(0xBF800000), u2s(0x3F000000), u2s(0x37800000),  # 2^-16 = 1 LSB
        u2s(0x37000000), u2s(0x46FFFE00), u2s(0x46FFFFFE), u2s(0x47000000),  # 32768.0 -> sat MAX
        u2s(0xC7000000), u2s(0x7F800000), u2s(0xFF800000), u2s(0x7FC00000),  # -32768, +Inf, -Inf, qNaN
    ]
    def gen_f32():
        r = rng.random()
        if r < 0.75:
            sign = rng.randint(0, 1)
            exp = rng.randint(108, 142)  # 2^-19 .. 2^15
            frac = rng.randint(0, 0x7FFFFF)
            return u2s((sign << 31) | (exp << 23) | frac)
        return rng.randint(I32_MIN, I32_MAX)
    f32_in = pad_to(f32_b, gen_f32)
    f32_e = [exact_f32_bits_to_q16(b) for b in f32_in]

    return {
        "MUL": (mul_a, mul_b_l, mul_e),
        "DIV": (div_a, div_b_l, div_e),
        "SQRT": (sqrt_in, sqrt_e),
        "ISQRT": (isqrt_in, isqrt_e),
        "SIN": (trig_in, sin_e),
        "COS": (trig_in, cos_e),
        "TAN": (tan_in, tan_e),
        "ATAN": (atan_in, atan_e),
        "ATAN2": (atan2_y, atan2_x, atan2_e),
        "EXP2": (exp2_in, exp2_e),
        "LOG2": (log2_in, log2_e),
        "EXP": (exp_in, exp_e),
        "LOG": (log_in, log_e),
        "POW": (pow_a, pow_b_l, pow_e),
        "UNORM8": (u8_in, u8_e),
        "F32BITS": (f32_in, f32_e),
    }


def fmt_i32(v: int) -> str:
    if v == I32_MIN:
        return "(-2147483647i32 -% 1i32)"
    return f"{v}i32"


def emit_array(lines: list[str], name: str, vals: list[int]) -> None:
    lines.append(f"pub fixed int32[{len(vals)}]:{name} = [")
    for i in range(0, len(vals), 12):
        chunk = vals[i : i + 12]
        sep = "," if (i + 12) < len(vals) else ""
        lines.append("    " + ", ".join(fmt_i32(x) for x in chunk) + sep)
    lines.append("];")


def print_luts() -> None:
    inv_2pi_q60 = r_dec(Decimal(1 << 60) / TWO_PI)
    sin_lut = [r_dec(dec_sin_small(Decimal(k) * HALF_PI / Decimal(256)) * Decimal(TWO30)) for k in range(257)]
    sin_c2 = [
        r_dec(
            (
                dec_sin_small((Decimal(k) + Decimal("0.5")) * HALF_PI / Decimal(256))
                - Decimal("0.5")
                * (
                    dec_sin_small(Decimal(k) * HALF_PI / Decimal(256))
                    + dec_sin_small(Decimal(k + 1) * HALF_PI / Decimal(256))
                )
            )
            * Decimal(4)
            * Decimal(TWO30)
        )
        for k in range(256)
    ]
    atan_lut = [r_dec(dec_atan_unit(Decimal(k) / Decimal(256)) * Decimal(TWO30)) for k in range(257)]
    two29 = 1 << 29
    exp2_lut = [r_dec(((Decimal(k) / Decimal(256)) * LN2).exp() * Decimal(two29)) for k in range(257)]
    exp2_c2 = [
        r_dec(
            (
                (((Decimal(k) + Decimal("0.5")) / Decimal(256)) * LN2).exp()
                - Decimal("0.5")
                * (
                    ((Decimal(k) / Decimal(256)) * LN2).exp()
                    + ((Decimal(k + 1) / Decimal(256)) * LN2).exp()
                )
            )
            * Decimal(4)
            * Decimal(two29)
        )
        for k in range(256)
    ]
    log2_lut = [r_dec(((Decimal(1) + Decimal(k) / Decimal(256)).ln() / LN2) * Decimal(TWO30)) for k in range(257)]
    log2_c2 = [
        r_dec(
            (
                ((Decimal(1) + (Decimal(k) + Decimal("0.5")) / Decimal(256)).ln() / LN2)
                - Decimal("0.5")
                * (
                    ((Decimal(1) + Decimal(k) / Decimal(256)).ln() / LN2)
                    + ((Decimal(1) + Decimal(k + 1) / Decimal(256)).ln() / LN2)
                )
            )
            * Decimal(4)
            * Decimal(TWO30)
        )
        for k in range(256)
    ]

    out: list[str] = [
        f"fixed int64:INV_2PI_HI = {inv_2pi_q60 >> 30}i64;",
        f"fixed int64:INV_2PI_LO = {inv_2pi_q60 & ((1 << 30) - 1)}i64;",
        f"fixed int64:PI_Q30 = {r_dec(PI * Decimal(TWO30))}i64;",
        f"fixed int64:HALF_PI_Q30 = {r_dec(HALF_PI * Decimal(TWO30))}i64;",
        f"fixed int64:LN2_Q30 = {r_dec(LN2 * Decimal(TWO30))}i64;",
        f"fixed int64:LOG2_E_Q30 = {r_dec(LOG2_E * Decimal(TWO30))}i64;",
    ]
    for nm, arr in (
        ("SIN_LUT", sin_lut),
        ("SIN_C2", sin_c2),
        ("ATAN_LUT", atan_lut),
        ("EXP2_LUT", exp2_lut),
        ("EXP2_C2", exp2_c2),
        ("LOG2_LUT", log2_lut),
        ("LOG2_C2", log2_c2),
    ):
        emit_array(out, nm, arr)
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-luts", action="store_true", help="Print exact Q2.30 LUT declarations for q16_rt.npk")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests/golden/q16_rt_vectors.npk")
    args = ap.parse_args()

    if args.print_luts:
        print_luts()
        return

    vecs = build_vectors()
    lines: list[str] = [
        "// GENERATED BY scripts/gen_q16_vectors.py — DO NOT EDIT BY HAND.",
        "// WP-SHD-33 (AT-SHD-25): 4,112 exact rational/80-digit-Decimal golden vectors",
        "// per q16_rt function (4,096 sampled + 16 explicit limit/zero/boundary cases).",
        "mod:q16_rt_vectors;",
        "",
        f"pub fixed int64:Q16_VEC_COUNT = {N_VEC}i64;",
        "",
    ]
    for key, tup in vecs.items():
        if len(tup) == 2:
            emit_array(lines, f"VEC_{key}_IN", tup[0])
            emit_array(lines, f"VEC_{key}_EXP", tup[1])
        else:
            emit_array(lines, f"VEC_{key}_A", tup[0])
            emit_array(lines, f"VEC_{key}_B", tup[1])
            emit_array(lines, f"VEC_{key}_EXP", tup[2])
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out} ({len(vecs)} functions x {N_VEC} vectors = {len(vecs) * N_VEC} golden cases, {args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
