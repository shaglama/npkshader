# Using a shader from a program

A shader and its host agree on bytes: which struct lies in which buffer, where each member is, what is bound where. npkshader writes that down once, in the shader, and gives the
host a Nitpick module made from it. If a struct's size doesn't match, the program doesn't compile.

- [The host module](#the-host-module)
- [SPIR-V as constants](#spir-v-as-constants)
- [A `@gui_fragment` on the GPU](#a-gui_fragment-on-the-gpu)
- [Bundles](#bundles)
- [The compiler as a library](#the-compiler-as-a-library)

## The host module

```npksl
// particles.npksl
struct Step { dt: f32, count: u32, gravity: vec3<f32>, on: bool, };
struct Particle { at: vec3<f32>, speed: vec3<f32>, };
struct Particles { list: array<Particle>, };

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage, read_write> particles: Particles;

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= step.count || !step.on { return; }
    let p = particles.list[id.x];
    particles.list[id.x] = Particle(p.at + p.speed * step.dt, p.speed + step.gravity * step.dt);
}
```

`npkshaderc --target=npk-refl particles.npksl` writes `particles_refl.npk` with, among others:

```
pub struct:Step = {
    flt32:dt;            // 0: f32
    uint32:count;        // 4: u32
    flt32[3]:gravity;    // 8: vec3<f32>
    uint32:on_;          // 20: bool
};
pub fixed int64:STEP_BYTES = 24i64;
pub fixed int64:STEP_GRAVITY_OFFSET = 8i64;
```

- **Structs** for every uniform, storage and push-constant block and for vertex inputs, with exactly the shader's bytes. A vector is an array, a matrix and an array of vectors is
  one flat array. Where the layout has gaps there are `_pad` members. A name that means something in Nitpick, like `on`, gets a `_` behind it.
- **Sizes and offsets** as constants, strides of arrays and matrix columns too.
- **The bindings** as constants and as a table with Vulkan's numbers: group, binding, `VkDescriptorType`, `VkShaderStageFlags`, size, and the bytes per element of an array without a length.
- **Entry points** by name, workgroup sizes, and vertex attributes.
- A function `particles_refl_layout_holds` with an `assert_static` for each struct. The compiler evaluates it whether it's called or not.

The table holds every binding the shader declares, used or not, so it only changes when a declaration does.

## SPIR-V as constants

Nitpick can't embed a file. `--target=npk-spv` writes the words as a `pub fixed uint32[N]` instead, which the compiler puts into read-only memory: `PARTICLES_SPV` for `particles.npksl`,
and one constant for each `@gui_fragment`, named after it. The modules follow SPIR-V 1.6 and are valid for Vulkan 1.3 and 1.4. They need `maintenance4`, which is part of 1.3, and in the
`scalar` layout `scalarBlockLayout`.

## A `@gui_fragment` on the GPU

Its SPIR-V module has one fragment entry point, `main`. Together with `GUI_VERTEX_SPV` it makes a pipeline without vertex buffers: draw three vertices.

| | |
|---|---|
| Push constants, 12 bytes, fragment stage | `rect_px` as two `f32`, then `time_s`. The host module has the struct, `<Name>Push` |
| Set 0, binding 0, uniform buffer | `params`, if there are any |
| Location 0 | The colour, multiplied by alpha: blend with `ONE`, `ONE_MINUS_SRC_ALPHA` |

Nitpick reads a struct as bytes only when it's told to. This is a view of `params` for the call that fills the buffer, and nothing is copied:

```
string:bytes = string_from_bytes((@params) =>! wild uint8->, BADGE_PARAMS_BYTES);
relay vk_frame_block(@context, string_bytes(bytes));            // npkvulkan's
```

[`switch.npk.in`](../tests/gpu/switch.npk.in) is a whole program with two pipelines like that, on [npkvulkan](https://github.com/shaglama/npkvulkan).

The same widget on the CPU is a function call, described in [FAILOVER.md](FAILOVER.md).

## Bundles

`--target=npkshd` packs everything into one file with an XXH64 checksum. It's meant for tools and caches: programs that ship generated modules don't need it. `load_npkshd` in
[`npkshd_format.npk`](../src/api_cli/npkshd_format.npk) reads it and refuses any file that differs by a bit from what the compiler writes. The format is described at the top of that module.

## The compiler as a library

[`compiler_driver.npk`](../src/api_cli/compiler_driver.npk) is the compiler as a function. It reads and writes no file, starts no thread and keeps no state: sources and options go in, everything comes out.

```
use "npkshader/src/api_cli/compiler_driver.npk".*;

CompileOptions:options = raw default_compile_options("button");
options.targets = TARGET_SPIRV16 | TARGET_NPK_REFL | TARGET_NPK_CPU_SIMD;

ShaderSourceSet:sources = raw source_set_new();
discard(relay source_set_add(@sources, "button", text, options.limits));
discard(relay source_set_add(@sources, "ui::shapes", shapes, options.limits));

CompiledShaderBundle:made = raw compile_npksl_to_bundle(@sources, "button", @options);
if (!made.ok) { ... made.diags.items ... }
```

| | |
|---|---|
| `compile_npksl_to_bundle` | SPIR-V words, the text of the Nitpick modules, entry points, bindings, the bundle, messages |
| `check_npksl_diagnostics` in [`ide_lsp_diagnostics.npk`](../src/api_cli/ide_lsp_diagnostics.npk) | Only the messages, for an editor: the same ones, 4 ms for 300 lines |
| `interp_gui_fragment_tile_q16` in [`interp_q16.npk`](../src/backends/interp_q16.npk) | Draws a `@gui_fragment` as its CPU kernel would, bit for bit, without compiling anything: a preview while somebody edits the shader |
| `disassemble_spirv` in [`spirv_disasm_debug.npk`](../src/backends/spirv_disasm_debug.npk) | SPIR-V as text, as `spirv-dis` prints it or with the shader's lines between |
| `stdlib_ui_source` in [`stdlib_ui_sdf.npk`](../src/api_cli/stdlib_ui_sdf.npk) | Five shaders that come along: colour picker, gauge, sparkline, canvas grid, shimmer |

Programs that ship to users don't need any of it. They contain the generated modules and [`q16_rt.npk`](../src/rt/q16_rt.npk).
