# A widget that survives the GPU

Drivers crash and devices get lost. A toolkit can go on drawing text and rectangles by itself, but a widget that lives in a shader is gone. A `@gui_fragment` isn't: the compiler makes
a CPU kernel from it as well, which is compiled into the program and draws the same picture.

This page takes a progress badge from the shader to a picture drawn without a GPU. The files are in [`examples/badge`](../examples/badge), and one command does it all:

```sh
scripts/build.sh src/api_cli/npkshaderc_main.npk        # says where it put the program
examples/badge/run.sh build/npkshaderc_main.O2          # writes build/badge/badge.ppm
```

![The badge](images/badge.png)

## 1. The shader

```npksl
struct BadgeParams {
    @range(0.0, 1.0) fill: vec3<f32>,
    @range(0.0, 1.0) track: vec3<f32>,
    @range(0.0, 1.0) progress: f32,
    @range(0.0, 64.0) margin_px: f32,
};

const EDGE = 0.5;                                   // half a pixel to each side of an edge

// Distance in pixels to a box with half circles for ends; negative inside.
fn pill(p: vec2<f32>, half_size: vec2<f32>) -> f32 {
    let q = vec2<f32>(max(abs(p.x) - (half_size.x - half_size.y), 0.0), p.y);
    return length(q) - half_size.y;
}

@gui_fragment
fn badge(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: BadgeParams) -> vec4<f32> {
    let px = in_uv * rect_px;
    let half_size = rect_px * 0.5 - params.margin_px;
    let cover = saturate(EDGE - pill(px - rect_px * 0.5, half_size));

    let length_px = max(2.0 * half_size.x, 1.0);
    let along = saturate((px.x - params.margin_px) / length_px);
    let filled = saturate((params.progress - along) * length_px + EDGE);
    let away = along - fract(time_s * 0.5);
    let light = 0.25 * exp(away * away * -24.0);
    let color = mix(params.track, saturate(params.fill + light), filled);
    return vec4<f32>(color, 1.0) * cover;           // premultiplied
}
```

Everything is measured in pixels, so an edge is as sharp at 100 pixels as at 1,000. The derivative functions, which other shaders use for that, don't exist here: a CPU kernel has no neighbours to compare with.

## 2. Mind the range

The kernel has 16 bits before the point. The first version of this shader divided by the width as it was, and the compiler had something to say:

    badge.npksl:24:59: warning: result can reach -134217728 and 134217727, outside the CPU kernel's Q16.16 range of -32768 to 32768 [WShdCpuRange]
        let filled = saturate((params.progress - along) * 2.0 * half_size.x + EDGE);

It was right. A target narrower than its margins makes the width zero or less, and then `along` can be anything. `max(…, 1.0)` and a `saturate` say what was meant. The usual ways out:

- Say in `@range` what a parameter can be. The host's values are clamped to it.
- Clamp where a value is made, not where it's used.
- Divide before multiplying: `p / size * k` instead of `p * k / size`.
- Take `fract` of the clock early: `fract(time_s * 0.5)`.
- Leave out noise like `fract(sin(x) * 43758.5)`. It lives on bits a CPU kernel doesn't have.

A kernel never crashes, whatever happens: values stop at the end of the range. But then the picture is different from the GPU's. Without warnings it's the same, but for a step of
1/255 here and there: for the five shaders that come with npkshader, no channel of any pixel of the 54 test pictures is off by more.

That's for soft edges. Where `step` or a comparison chooses between two colours exactly in the middle of a pixel, the two can decide differently, and with a pattern of straight lines that can be a whole
column. Antialiased edges, like all in this shader, don't have that.

## 3. The modules

    npkshaderc --target=npk-refl,npk-cpu-simd badge.npksl

`badge_refl.npk` has the struct `BadgeParams` as the shader declares it, and `badge_params_to_q16`, which turns it into what the kernel takes. `badge_cpu_fb.npk` has the kernel:

```
pub func:eval_badge_tile_q16 = NIL(
    uint8[]:dst, int64:stride_bytes, int32:x0, int32:y0, int32:w, int32:h, int32:rect_w, int32:rect_h, int32:time_q16,
    BadgeParamsQ16:params
)
```

It draws the pixels `x0 .. x0 + w` by `y0 .. y0 + h` of a widget of `rect_w` by `rect_h` into `dst`: four bytes each, blue, green, red, alpha, multiplied by alpha. `time_q16` is the clock in
1/65,536 of a second. If the tile doesn't fit, it fails with `EShdKernelSpan` and has written nothing. Tiles can have any size and come in any order; the picture doesn't depend on it.

Both import [`q16_rt.npk`](../src/rt/q16_rt.npk), so a copy of that belongs beside them, or `--rt-import` says where it is.

## 4. The program

The part of [`badge.npk`](../examples/badge/badge.npk) that matters:

```
BadgeParams:params = BadgeParams{
    fill: [0.25f32, 0.55f32, 0.95f32], track: [0.2f32, 0.22f32, 0.26f32], progress: 0.65f32, margin_px: 8.0f32
};
relay eval_badge_tile_q16(page[0i64...page.count], stride, 0i32, 0i32, WIDTH, HEIGHT, WIDTH, HEIGHT, 32768i32, raw badge_params_to_q16(params));
```

While there's a GPU, the bytes of `params` go into a uniform buffer and the program draws with the SPIR-V, see [HOST.md](HOST.md#a-gui_fragment-on-the-gpu). When the device is lost, it calls the kernel with the same
struct from the next frame on. Nothing is compiled or loaded at that moment, and nothing can fail: NIKOS proves for the kernels of the test shaders that no input makes one trap.

[`switch.npk.in`](../tests/gpu/switch.npk.in) does that with two widgets of the library. It draws them with Vulkan, kills the process with the graphics driver in the middle, and goes on with the kernels; the test compares its
frames with those of a run without the accident.

## What it costs

Between 140 and 410 nanoseconds per pixel for the shaders that come along, on one core of an older server ([figures](../roadmap/PERF-BASELINE.md)). A 480 by 96 badge takes some milliseconds; a
full screen would take too long for 60 frames a second. The kernel uses the thread it's called on. Several threads can draw one widget, each its own part.
