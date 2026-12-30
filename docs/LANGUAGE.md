# NpkSL

NpkSL is [WGSL](https://www.w3.org/TR/WGSL/) made smaller and stricter, plus four attributes of its own: `@gui_fragment`, `@max_trips`,
`@push_constant` and `@range`. A shader that uses none of the four is a WGSL shader with the same meaning. The other way round doesn't hold:
what this page doesn't list is refused with a message, never accepted silently.

Every example on this page is compiled by the test suite.

- [A shader](#a-shader)
- [Types](#types)
- [Constants, variables, functions](#constants-variables-functions)
- [Statements and loops](#statements-and-loops)
- [Expressions](#expressions)
- [Built-in functions](#built-in-functions)
- [Entry points](#entry-points)
- [Buffers, textures, push constants](#buffers-textures-push-constants)
- [`@gui_fragment`](#gui_fragment)
- [Modules and `@if`](#modules-and-if)
- [What can't go wrong](#what-cant-go-wrong)
- [Limits](#limits)
- [Next to WGSL](#next-to-wgsl)

## A shader

```npksl
struct Scene {
    view: mat4x4<f32>,
    light: vec3<f32>,
    exposure: f32,
};
@group(0) @binding(0) var<uniform> scene: Scene;

struct Surface {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>) -> Surface {
    return Surface(scene.view * vec4<f32>(position, 1.0), normal);
}

@fragment
fn fs(in: Surface) -> @location(0) vec4<f32> {
    let lit = max(dot(normalize(in.normal), scene.light), 0.0);
    return vec4<f32>(vec3<f32>(lit * scene.exposure), 1.0);
}
```

A file is a module: any number of declarations, in which constants, types and variables stand above their first use and functions in any order.
All of its entry points come out together. There's no preprocessor. `//` starts a comment that ends with the line, `/* */` can be nested.

## Types

| | |
|---|---|
| `bool`, `i32`, `u32`, `f32` | There's no `f16`, and there are no numbers without a type: `1` is an `i32`, `1u` a `u32`, `1.0` and `1e-3` are `f32` |
| `vec2<T>`, `vec3<T>`, `vec4<T>` | of any of the four. `vec3f`, `vec2i`, `vec4u` for short |
| `mat2x2<f32>` to `mat4x4<f32>` | columns first, `mat3x4` has three columns of four. `mat4x4f` for short |
| `array<T, N>` | `N` a constant from 1 to 65,536 |
| `array<T>` | only as the last member of a storage buffer |
| `struct` | up to 128 members, up to 8 deep |
| `alias Name = T;` | another name for a type |
| `texture_2d<T>`, `sampler`, `texture_storage_2d<F, write>`, `atomic<T>` | see [below](#buffers-textures-push-constants) |

Nothing converts by itself. `f32(n)`, `i32(x)`, `u32(b)`, `vec3<f32>(v)` do it where they're written: to an integer towards zero, and to the
nearest one there is if the number is out of range. A `T()` without arguments is zero.

```npksl
struct Ray { origin: vec3<f32>, dir: vec3<f32>, };
alias Hit = vec2<f32>;

fn along(ray: Ray, t: f32) -> vec3<f32> { return ray.origin + ray.dir * t; }

@fragment
fn fs(@location(0) uv: vec2<f32>, @location(1) @interpolate(flat) index: u32) -> @location(0) vec4<f32> {
    let ray = Ray(vec3<f32>(uv, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var steps = array<f32, 4>(0.1, 0.2, 0.4, 0.8);
    steps[index] = 1.0;
    let hit = Hit(steps[index], f32(index) / 4.0);
    return vec4<f32>(along(ray, hit.x), hit.y);
}
```

## Constants, variables, functions

`const` is known when the shader is compiled, `let` has one value, `var` can change. A `const` can have any type a value can have, and is made
of literals, other constants, operators, conversions, constructors and built-in functions of these. `const_assert` checks one while compiling.

```npksl
const PI = 3.14159265;
const TURN = 2.0 * PI;
const TAPS = 4 * 2 + 1;
const WEIGHTS = array<f32, 3>(0.25, 0.5, 0.25);
const WARM = vec3<f32>(1.0, 0.85, 0.6) * 0.9;
const_assert TAPS % 2 == 1;

fn wave(x: f32, phase: f32) -> f32 {
    return 0.5 + 0.5 * sin(x * TURN + phase);
}

@fragment
fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var sum = 0.0;
    for (var i = 0; i < 3; i++) {
        sum += WEIGHTS[i] * wave(uv.x + f32(i - 1) / f32(TAPS), uv.y);
    }
    return vec4<f32>(WARM * sum, 1.0);
}
```

Functions take and return values; there are no pointers. A function can't call itself, not even through others, and calls go 16 deep at most.
All names of a program are different: a constant, a type, a variable and a function can't share one. A block can use a name again that is
declared outside of it.

## Statements and loops

`if` and `else if`, `switch` on `i32` or `u32` with a `default` and without falling through, `for`, `while`, `loop` with `continuing` and
`break if`, `break`, `continue`, `return`, and `discard` in `@fragment`. The condition needs no parentheses.

**Every loop ends.** A `for` that counts from one constant to another is fine as it is. Any other loop says how often it runs at most, and stops there:

```npksl
struct Points { at: array<vec2<f32>>, };
struct Job { steps: u32, speed: f32, };
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read_write> points: Points;

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    var p = points.at[id.x];
    var left = job.steps;
    @max_trips(256) while left > 0u {               // `steps` comes from the host: anything could be in it
        p += vec2<f32>(job.speed, 0.0);
        left--;
    }
    for (var i = 0; i < 4; i++) { p.y *= 0.5; }     // four times
    points.at[id.x] = p;
}
```

One loop runs 65,536 times at most, and one invocation 16,777,216 rounds of all its loops together, in the worst case; a shader that could do
more doesn't compile. In `@gui_fragment` it's 256 and 1,024.

## Expressions

Arithmetic `+ - * / %`, comparisons, `&& || !` on `bool`, `& | ^ ~ << >>` on integers. The number of a shift is a `u32`. As in WGSL, some operators
need parentheses to stand side by side, because people read them differently: `(a & 1u) == 0u`, `(a + 1u) << 2u`, `a || (b && c)`. A scalar goes with a vector component by component, matrices multiply as in algebra.

`v.xy`, `v.rgb`, `v.zyx` read components. Writing goes one at a time: `v.x = 1.0`. Vectors, matrices and arrays take an index.

`&&` and `||` look at their right side only if the left one doesn't decide. If the right side calls a function of the shader, that's a branch, which a `continuing` block and the last part of a `for` can't hold.

Integers wrap around. `x / 0` is `x`, `x % 0` is `0`, and the smallest integer divided by `-1` stays what it is. A shift counts modulo 32.

## Built-in functions

| In every stage | |
|---|---|
| Numbers | `abs min max clamp saturate sign floor ceil round trunc fract mix step smoothstep` |
| Powers and angles | `sqrt inverseSqrt pow exp exp2 log log2 sin cos tan atan atan2` |
| Vectors | `length distance dot normalize` |
| Choosing | `select all any` |

| Not in `@gui_fragment` | |
|---|---|
| Numbers | `asin acos cross reflect determinant transpose` |
| Derivatives, in `@fragment` | `dpdx dpdy fwidth`, and each with `Coarse` or `Fine` behind it |
| Textures | `textureSample` in `@fragment`; `textureSampleLevel textureLoad textureDimensions textureNumLevels` |
| Buffers | `arrayLength` |
| In `@compute` only | `atomicLoad atomicStore atomicAdd atomicSub atomicMax atomicMin atomicAnd atomicOr atomicXor atomicExchange`, `workgroupBarrier storageBarrier`, `textureStore` |

Derivatives, `textureSample` and barriers need all invocations of a group together. Where some of them may have gone another way, such as behind an
`if` on something that differs between them, they're refused. `textureSampleLevel` works everywhere.

## Entry points

`@vertex`, `@fragment`, `@compute @workgroup_size(x, y, z)` and [`@gui_fragment`](#gui_fragment). Inputs and outputs are parameters, results, or
members of a struct, each with `@location(n)` or `@builtin(name)`:

| Built-in | Type | Where |
|---|---|---|
| `vertex_index`, `instance_index` | `u32` | in, `@vertex` |
| `position` | `vec4<f32>` | out, `@vertex`; in, `@fragment` |
| `front_facing` | `bool` | in, `@fragment` |
| `frag_depth` | `f32` | out, `@fragment` |
| `global_invocation_id`, `local_invocation_id`, `workgroup_id`, `num_workgroups` | `vec3<u32>` | in, `@compute` |
| `local_invocation_index` | `u32` | in, `@compute` |

Integers between the vertex and the fragment stage need `@interpolate(flat)`. Two outputs at `@location(0)` with `@blend_src(0)` and `@blend_src(1)`
are blended together, which subpixel text needs.

## Buffers, textures, push constants

```npksl
struct Light { at: vec3<f32>, reach: f32, };
struct Lights { count: u32, list: array<Light>, };
struct Draw { tint: vec4<f32>, layer: u32, };

@push_constant var draw: Draw;
@group(0) @binding(0) var<storage, read> lights: Lights;
@group(1) @binding(0) var albedo: texture_2d<f32>;
@group(1) @binding(1) var linear: sampler;

@fragment
fn fs(@location(0) uv: vec2<f32>, @location(1) at: vec3<f32>) -> @location(0) vec4<f32> {
    let color = textureSample(albedo, linear, uv) * draw.tint;
    var light = 0.0;
    @max_trips(64) for (var i = 0u; i < min(lights.count, arrayLength(&lights.list)); i++) {
        let l = lights.list[i];
        light += saturate(1.0 - distance(l.at, at) / max(l.reach, 0.001));
    }
    return vec4<f32>(color.rgb * light, color.a);
}
```

`var<uniform>`, `var<storage, read>` and `var<storage, read_write>` hold a struct and have a `@group` and a `@binding`, no two the same. One struct can be the
`@push_constant`: 256 bytes, or 128 with `--vulkan-version=1.3`. In `@compute` there are also `var<workgroup>`, `atomic<i32>` and `atomic<u32>`, and
`texture_storage_2d` with `rgba8unorm`, `rgba16float`, `r32float` or `r32uint` for writing.

An index past the end reads or writes the last element, one below zero the first. A storage array of length zero reads zero and ignores writes.
`textureLoad` clamps its coordinates in the same way. How the host fills the buffers is in [HOST.md](HOST.md).

## `@gui_fragment`

A fragment shader for a widget that also becomes a CPU kernel, so the widget is still drawn when the GPU isn't there. Its signature is fixed; the
last parameter can be left out:

```npksl
struct Ring {
    @range(0.0, 1.0) color: vec4<f32>,
    @range(1.0, 64.0) width_px: f32,
    @range(1.0, 24.0) parts: i32,
};
const TURN = 6.2831853;

@gui_fragment
fn ring(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: Ring) -> vec4<f32> {
    let p = (in_uv - 0.5) * rect_px;
    let radius = min(rect_px.x, rect_px.y) * 0.5 - params.width_px;
    let cover = saturate(params.width_px * 0.5 + 0.5 - abs(length(p) - radius));
    let along = (atan2(p.y, p.x) / TURN + 0.5) * f32(params.parts);
    return params.color * cover * step(0.2, fract(along + time_s * 0.5));
}
```

- `in_uv` is the centre of the pixel from 0 to 1, with y downwards. `rect_px` is the size of the target, up to 8,192 each way. `time_s` is the caller's clock, below 4,096 seconds.
- `params` is up to 1,024 bytes of `f32`, `i32`, `u32`, their vectors, matrices, fixed arrays and structs of these. `@range(lo, hi)` on a member clamps what the host passes.
- The result is sRGB with the colour multiplied by alpha, each from 0 to 1.
- No textures, buffers, derivatives, `discard` or barriers. For the width of an antialiased edge, count in pixels: one is `1.0 / rect_px` in `in_uv`.
- The CPU calculates with 16 bits before and 16 behind the point: from -32,768 to 32,768 in steps of 1/65,536. The compiler works out what each value can reach, and warns
  where it could leave that range. `@range` tells it what the host won't exceed. `--deny=cpu-range` makes the warnings errors.

[FAILOVER.md](FAILOVER.md) takes such a shader all the way into a program.

## Modules and `@if`

`import a;` makes everything `a.npksl` declares known here, `import a::{x, y};` only `x` and `y`. A module in a directory is `ui::shapes`, in `ui/shapes.npksl`. A name can say where it comes
from: `shapes::pill`. What a module imports itself isn't passed on. Two modules can't import each other.

```npksl
// ui/shapes.npksl
fn pill(p: vec2<f32>, half_size: vec2<f32>) -> f32 {
    let q = vec2<f32>(max(abs(p.x) - (half_size.x - half_size.y), 0.0), p.y);
    return length(q) - half_size.y;
}
fn cover(distance_px: f32) -> f32 { return saturate(0.5 - distance_px); }
```

```npksl
import ui::shapes::{pill, cover};

@if(OUTLINE) const LINE_PX = 2.0;

@gui_fragment
fn button(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32) -> vec4<f32> {
    var d = pill((in_uv - 0.5) * rect_px, rect_px * 0.5 - 1.0);
    @if(OUTLINE) { d = abs(d + LINE_PX) - LINE_PX; }
    return vec4<f32>(0.2, 0.5, 0.9, 1.0) * cover(d);
}
```

`@if(NAME)` keeps the declaration, member or statement behind it, or leaves it out. The names come from the caller, `--feature=OUTLINE` on the command line, and are off if nobody
sets them; `!`, `&&`, `||` and the module's own `bool` constants work too. What is left out isn't even checked.

## What can't go wrong

These hold for every shader that compiles. The compiler puts what they need into the code, and it's part of the language, not an option.

- No index leaves its array, buffer or texture.
- No division, shift or conversion is undefined.
- Every loop ends, after a number of rounds that's known beforehand.
- Nothing that needs all invocations together runs where they could have parted.
- The CPU kernel of a `@gui_fragment` never traps, whatever it's given.

## Limits

| | |
|---|---:|
| Source of a module | 1 MiB |
| Nesting of expressions, statements and imports | 64 |
| Struct members, nesting of structs | 128, 8 |
| Array length | 65,536 |
| Parameters of a function | 255 |
| Calls within calls | 16 |
| Rounds of one loop, of all loops of an invocation | 65,536 and 16,777,216 |
| The same in `@gui_fragment` | 256 and 1,024 |
| Push constants | 256 bytes, 128 for Vulkan 1.3 |
| `params` of a `@gui_fragment` | 1,024 bytes |
| Invocations of a workgroup | 256 |
| Instructions of a module, inside the compiler | 65,536 |

## Next to WGSL

Not here: `f16`, abstract numbers, `override`, `var<private>`, pointers (but for `&` in `arrayLength` and the atomics), `enable`, `requires` and `diagnostic`, 3D, cube, array, multisampled and
depth textures, `&` and `|` on `bool`, and swizzles on the left of `=`.

Stricter: names in a program are all different; constants, types and variables are declared above their first use; loops need a bound.

Different in one point: WGSL refuses `1 / 0` and overflow in constants. Here they have the value they'd have at run time, except where the compiler itself needs the number, such as the length of an array.
