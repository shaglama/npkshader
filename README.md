# npkshader

[![CI](https://github.com/shaglama/npkshader/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shaglama/npkshader/actions/workflows/ci.yml)

A shader compiler for Vulkan that also makes CPU kernels, so that a widget drawn by a shader is still there when the GPU isn't. It reads NpkSL, a strict subset of WGSL, and writes
SPIR-V 1.6 and [Nitpick](https://github.com/alternative-intelligence-cp/nitpick) source. It's written from scratch in Nitpick, without glslang, Tint, DXC or SPIRV-Tools.

![Five shaders of the library, drawn by their CPU kernels](docs/images/ui-shaders.png)

*Colour picker, gauge, sparkline, canvas and placeholder come with npkshader. These pictures were drawn on the CPU. On the GPU, no channel of any pixel differs by more than 1 of 255.*

- **SPIR-V for Vulkan 1.3 and 1.4** from vertex, fragment and compute shaders, on file or as constants in a program.
- **The host's side of every buffer**: structs, sizes, offsets and bindings as a Nitpick module. A struct of the wrong size doesn't compile.
- **`@gui_fragment`**, a shader for a widget. It becomes a GPU pipeline and a CPU kernel in 16.16 fixed point that draws the same picture.
- **Nothing undefined**: indices are clamped, divisions and conversions have a value, and every loop has an end. That's part of the language, not an option.
- **Messages that help**, with the line, the place and one message per mistake, the same ones in an editor in 4 ms.
- **The same bytes every time**, whatever the machine, the directory or the order of the files.
- **Small**: one static program of 1.5 MB, or a library that reads no files and starts no threads.

```npksl
struct Knob { @range(0.0, 1.0) value: f32, @range(0.0, 1.0) color: vec3<f32>, };

@gui_fragment
fn knob(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: Knob) -> vec4<f32> {
    let p = (in_uv - 0.5) * rect_px;
    let radius = min(rect_px.x, rect_px.y) * 0.5 - 2.0;
    let disc = saturate(radius + 0.5 - length(p));
    let lit = step(atan2(p.x, p.y) / 6.2831853 + 0.5, params.value);
    return vec4<f32>(mix(vec3<f32>(0.2), params.color, lit), 1.0) * disc;
}
```

    npkshaderc --target=spirv16,npk-refl,npk-cpu-simd knob.npksl

## Documentation

| | |
|---|---|
| [The language](docs/LANGUAGE.md) | NpkSL on one page: types, statements, functions, stages, limits, and how it differs from WGSL |
| [The command line](docs/CLI.md) | Options, files, messages, use in a build |
| [Using a shader from a program](docs/HOST.md) | The host module, SPIR-V as constants, pipelines, the compiler as a library |
| [A widget that survives the GPU](docs/FAILOVER.md) | From a shader to a picture drawn without a GPU, step by step |
| [How fast it is](roadmap/PERF-BASELINE.md) | Compiler, editor check and kernels, measured |
| [The plan](research/NPKSHADER-MASTER-BLUEPRINT.md) and [where it stands](roadmap/MILESTONES.md) | How npkshader was designed and what has been checked; for its developers |

## What's missing

Metal and Direct3D. The language and the compiler are made for them, but the back ends come with the Windows and macOS versions of the [GUI stack](https://github.com/shaglama/npkgui) this is
part of. And a test on a graphics card: so far every shader has run on lavapipe, Mesa's Vulkan for the CPU.

## Build it

You need Linux on x86-64, Python 3.11 or newer, LLVM 20.1.8 (`llc`, `opt` and `ld.lld`, in `/usr/lib/llvm-20/bin` or where `LLVM_BIN` says), and the Nitpick compiler `npkc` at the
commit in [`.github/ci/pins.env`](.github/ci/pins.env), in the `PATH` or where `NPKC` says.

```sh
scripts/build.sh -o build src/api_cli/npkshaderc_main.npk
build/npkshaderc_main.O2 --help                          # copy it to anywhere as npkshaderc
examples/badge/run.sh build/npkshaderc_main.O2           # build/badge/badge.ppm
```

On Ubuntu 26.04, `.github/ci/setup-tools.sh DIR` fetches all of it, checks it against the pinned hashes and writes `DIR/env.sh` to source.

## Test it

```sh
NPKSHADER_ALLOW_NO_NIKOS=1 scripts/ci.sh                 # everything but the proofs, some 15 minutes
scripts/ci.sh                                            # with NIKOS installed
python3 tests/wp19_cli/wp19_cli.py                       # one suite
```

GitHub runs the first of these for every push and pull request; it doesn't have NIKOS. Four suites run shaders on Vulkan, by way of [npkvulkan](https://github.com/shaglama/npkvulkan). They need that
and Nitpick checked out beside this repository, a C compiler, and the packages `mesa-vulkan-drivers` and `vulkan-validationlayers`; without these, `NPKSHADER_ALLOW_NO_GPU=1` leaves them out. Where `spirv-val` and `spirv-dis` are installed, they're asked too. Each suite says at its top what it checks, and
proves that it does by planting mistakes in copies of the source and catching them. Some of what they do:

| | |
|---|---|
| `tests/wp17_fuzz` | 50,000 random and damaged programs: no crash, no silent refusal, every result valid. 150 small programs that break one rule each, with the message they get |
| `tests/wp34_interp` | 269 shaders, 200 of them random: the CPU kernels and the interpreter draw the same bytes |
| `tests/wp15_cpu_kernel`, `tests/wp16_stdlib_ui` | Kernels against recorded pictures from lavapipe, for machines without it |
| `tests/wp22_gui_parity` | GPU and CPU draw the same 194 pictures; the driver is killed between two frames, and the kernels draw the next one. The other 30 example shaders run on Vulkan, and every number they write is compared with a second calculation |
| `tests/wp20_safety` | Everything that has to be refused is. On Vulkan: 32,670 results of operators at the edges of their types, endless loops that end, 990 reads and writes far outside of arrays that stay inside |
| `tests/wp27_generated` | NIKOS proves the generated modules for every input, and that no index, sum, division or shift in a kernel can trap |
| `tests/wp21_layout` | Struct layouts against tables written by hand from the Vulkan specification, and random ones against a second calculation and on their way through a GPU and back |
| `tests/wp24_const_fold` | 40,000 pairs of numbers and 9,600 expressions through the constant folder, against Python |
| `tests/wp23_spirv_disasm` | The disassembler against `spirv-dis`, letter for letter |
| `tests/wp28_reproducible` | The same bytes from sources in any order |
| `tests/wp19_cli` | Every option of `npkshaderc`, and every shader in this documentation |

## The source

| | |
|---|---|
| `src/frontend` | From text to a syntax tree, imports, `@if` |
| `src/sema_safety` | Types, uniformity, loop bounds, index and arithmetic safety, memory layout, constant folding, pruning |
| `src/backends` | SPIR-V and its disassembler, host modules, CPU kernels and their range analysis, the interpreter |
| `src/rt/q16_rt.npk` | 16.16 fixed point, one number or four at a time. Programs with kernels contain it |
| `src/api_cli` | The driver, the bundle format, the editor's check, `npkshaderc`, the UI shaders |
| `src/contracts` | The types that all of them share, and the checker that every pass has to satisfy |
| `src/seed` | The first proof, from before there was a compiler |

`python3 scripts/gen_stdlib_ui.py` puts the UI shaders into `stdlib_ui_sdf.npk` after one was changed, and `scripts/gen_q16_vectors.py` makes the test vectors of the runtime.

## License

Apache-2.0. See [LICENSE](LICENSE).
