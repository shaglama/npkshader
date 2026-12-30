Model: Neon
Date: 2026-12-27
Project: `npkshader` (Pure-Nitpick AOT Shader Language, WGSL-Subset Frontend, Safety Sanitizer & Multi-Target SPIR-V 1.6 / MSL / HLSL / CPU-SIMD Compiler)
Target Repository: `https://github.com/shaglama/npkshader` (initial commit `d73e5f1fb6e25599b7ed6a45162ca75cbdd36c33`, `Apache-2.0`)
Wave: Nitpick GUI Ecosystem Wave `F1` (AOT GPU/CPU Shaders & Compile-Time Host Reflection)
Companion Repositories: `npkvulkan` (`8c9b515`), `npkrender-gpu` (custom pipelines, `PORT-GPU-06`; its later Metal and Direct3D 12 devices are what the deferred `msl` and `hlsl` targets are for), `npkrender-fb` (`c6fadab`), `npkrender-scene` (`c3dab1e`), `npkgui` (`80aed38`)
Mandate: `safety > correctness > performance > all else` (`100% --extra-picky=no-wildx`, zero C++ `glslang`/`shaderc`/`DXC`/`Tint`, WGSL-compatible zero-preprocessor `NpkSL`, mandatory bounds-clamping + loop-TDR + WGSL uniformity + `OpSDiv` sanitizers, SPIR-V 1.6 + `.npk` reflection + `Q16.16` `simd<int32,4>` CPU failover kernels compiled into the application in the Linux first release, MSL and HLSL deferred to Wave `F2`, Z3/`npkprove` + NIKOS `SAFE`)

# `npkshader` Master Architecture & Parallel Implementation Blueprint

## 1. Executive Mandate & Five-Target AOT Architecture

**`shaglama/npkshader`** (`NPKShader -- Shader Library in Nitpick`, initial commit `d73e5f1fb6e25599b7ed6a45162ca75cbdd36c33`, `Apache-2.0`) is Nitpick's **100% pure, zero-C++, Ahead-of-Time (AOT) multi-target shader compiler, safety verifier, and host-reflection generator**.

Modern UI frameworks and GPU applications face a painful trilemma when authoring custom shaders:
- Linking C++ shader toolchains (`glslang`, `shaderc`, `SPIRV-Tools`, `DXC`, Chromium `Tint`) pulls `500,000+` lines of C++ into the build or runtime—exposing severe memory-corruption CVEs (`CVE-2026-40393` in Mesa NIR, `CVE-2026-14423` & `CVE-2026-14392` in Chrome `Tint`, `CVE-2025-6558` CISA KEV in `ANGLE`).
- Compiling shaders JIT at runtime causes multi-frame 16–80 ms pipeline-creation hitches (the exact failure mode that drove Flutter **`Impeller` / `impellerc`** to 100% build-time AOT compilation).
- Custom GPU widget shaders (`Makepad`-style procedural SDF gauges, color pickers, syntax highlights, waveform/plot surfaces) normally **break completely** when a GPU driver faults (`VK_ERROR_DEVICE_LOST`) and the application falls back to software rendering!

`npkshader` solves all three simultaneously by compiling a clean, preprocessor-free, deterministic **WGSL-compatible shader language (`NpkSL`)** through a formally verified intermediate representation (**`NpkShaderIR`**) into **five synchronized AOT outputs**:

1. **Validated SPIR-V 1.6 Binary (`npkvulkan::PORT-VK-05`)**: Targets Vulkan 1.4 (256-B push constants) and Vulkan 1.3 (128-B push constants), passing `npkvulkan`'s §2.4 11-section structural validator with zero C++ dependencies. Section 2.4 gives the emission rules and section 3 the two block-layout modes. The words are delivered as a `.spv` file and as a generated `*_spv.npk` module that holds them in a `pub fixed uint32[N]` constant: Nitpick has no construct that embeds a file at compile time, and a module-level `fixed` array is emitted as a read-only global, so the generated module is how SPIR-V reaches a program that must not read files at start-up.
2. **Metal Shading Language — MSL (`npkmetal`, Wave `F2`)**: Deferred with the Windows and macOS wave; not part of the Linux first release (`WP-SHD-12`, `WP-SHD-26`). Emits Metal 3.x source with flattened cross-stage `[[buffer(N)]]` / `[[texture(N)]]` / `[[sampler(N)]]` binding tables and explicit `packed_float3` / pad fields defeating Metal's 16-byte `float3` alignment trap (`wgpu#4522`).
3. **HLSL Shader Model 6.x (`npkd3d12`, Wave `F2`)**: Deferred likewise (`WP-SHD-13`, `WP-SHD-26`). Emits Direct3D 12 HLSL (`register(bN/tN/uN/sN, spaceG)`, `RootConstants`, 16-byte `cbuffer` straddle-aware struct layouts, and optional clip-space Y-inversion).
4. **Compile-Time Nitpick Host Reflection Module (`*_refl.npk`)**: Emits `#[derive(Copy)]` Nitpick host structs with explicit `_pad` fields, exact byte sizes, descriptor-set schemas, and compile-time offset assertions—turning CPU<->GPU ABI mismatches into **compile-time `npkc` errors**!
5. **Deterministic Nitpick `Q16.16` `simd<int32, 4>` CPU Tile Kernel (`*_cpu_fb.npk` for `@gui_fragment`)**: For pure 2D procedural UI shaders (`@gui_fragment`), `npkshader` emits a zero-float, `--extra-picky=no-wildx` Nitpick SIMD tile function. It is ordinary Nitpick source that is compiled into the application, and nothing is loaded at run time. `npkrender-fb` has no hook that calls it: when the GPU path is gone, the toolkit calls the kernel to fill a page of pixels and submits that page with an `AtlasBlit`, so that custom `npkgui` widget shaders survive live `Vulkan -> Framebuffer` failover with near-pixel-identical visuals. Section 2.5 states what "near" means and for which shaders.

The first release builds outputs 1, 4 and 5. Section 2.7 gives the build order and says what hot reload can and cannot do.

---

## 2. `NpkSL` Language Contract, Four Mandatory Safety Passes & 2025–2026 CVE Defenses

### 2.1 Preprocessor-Free Deterministic `NpkSL` (WGSL Subset + `@gui_fragment`)

Drawing on **W3C WGSL (Oct 2026)** ([W3C WGSL](https://www.w3.org/TR/WGSL/)), **`WESL` (`@if` / module imports)**, **Chromium `Tint` per-backend IR dialects**, and **Khronos `Slang`**:
- **Zero C Preprocessor & Zero Implicit Conversions**: No `#define` macro bombs, no textual `#include` ambiguity, and **zero implicit numeric/boolean promotions** (`1 + 1.0` or `u32 + i32` is a type error—matching Nitpick's own zero-implicit-conversion philosophy!).
- **Entry-Point Stages**:
  - `@vertex`, `@fragment`, `@compute @workgroup_size(X, Y, Z)` (verifying `X * Y * Z <= 256` for portable Vulkan 1.4 / `128` for Vulkan 1.3 baseline).
  - **`@gui_fragment`**: Restricted pure 2D UI procedural shader stage receiving `(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: UniformStruct) -> vec4<f32>` (premultiplied RGBA). Statically forbids `textureSample`, storage writes, atomics, barriers, and unbounded loops so it compiles cleanly to **both** GPU fragment shaders and `Q16.16` `simd<int32, 4>` CPU tile kernels (section 2.5)!

#### `NpkSL` v1 language subset

`NpkSL` is WGSL made stricter, plus four attributes (`@gui_fragment`, `@max_trips`, `@push_constant`, `@range`). A program that uses none of the four is also a WGSL program with the same meaning; the converse does not hold. Anything not listed here is rejected with `EShdUnsupported` and a `line:col` span, never accepted silently.

- **Scalars**: `bool`, `i32`, `u32`, `f32`. No `f16` and no abstract numeric types: an unsuffixed integer literal is `i32`, a literal with a `.` or an exponent is `f32`, and the suffixes `i`, `u`, `f` are accepted. Integer literals are decimal or hexadecimal; float literals are decimal only and are converted to the nearest `f32`, ties to even, by exact integer arithmetic (at most `40` significant digits and a decimal exponent in `-60..60`, otherwise rejected), so the bits in the SPIR-V do not depend on the host.
- **Composites**: `vec2/3/4<T>` over the four scalars, `matCxR<f32>` for `C, R` in `2..4`, `array<T, N>` with a constant `1 <= N <= 65,536`, `struct` (at most `128` members, nesting depth at most `8`, no recursion). A runtime-sized `array<T>` only as the last member of a `var<storage>` struct, and never in `@gui_fragment`.
- **Resources**: `var<uniform>`, `var<storage, read>` and `var<storage, read_write>` structs with `@group`/`@binding`; at most one `@push_constant` struct per module; `texture_2d<f32|i32|u32>` and `sampler`; and in `@compute` only, `texture_storage_2d<rgba8unorm|rgba16float|r32float|r32uint, write>`, `atomic<i32|u32>` and `var<workgroup>`. No 3D, cube, array, multisampled, depth or external textures, no comparison samplers, no `binding_array`.
- **Entry-point I/O**: `@location(n)` inputs and outputs of `f32`/`i32`/`u32` scalars and vectors; `@interpolate(flat)`, required on integer fragment inputs; `@builtin(position | vertex_index | instance_index | front_facing | frag_depth | global_invocation_id | local_invocation_id | local_invocation_index | workgroup_id | num_workgroups)`; and `@blend_src(0|1)` on a pair of `@location(0)` fragment outputs for dual-source blending, which the LCD text shader of `npkrender-gpu` needs.
- **Declarations**: module-scope `const`, `alias`, `struct`, `fn`, `const_assert`, and the resource variables above. No `override`, no `var<private>`, no `enable`, `requires` or `diagnostic` directives.
- **Functions**: parameters and results are values. No pointer types and no `&` or `*` in user code, except the fixed form `arrayLength(&s.member)`. No overloading of user functions. The call graph must be acyclic (a cycle is `EShdRecursion`) and at most `16` calls deep, so every back end may inline everything.
- **Statements**: `let`, `var`, assignment and compound assignment, `++`/`--`, `if`/`else`, `switch` on `i32`/`u32` with a `default` and no fallthrough, `for`, `while`, `loop { ... continuing { ... break if c; } }`, `break` (out of the innermost loop or `switch`), `continue`, `return`, call statements, and `discard` in `@fragment` only. A `continuing` block holds plain statements only (no block, branch, loop or jump) and, like the update of a `for`, no access to an array without a length: the bounds check of such an access is a branch, for which a loop's last block has no room.
- **Names**: constants, types, variables and functions of a module share one namespace, a name is declared once per block, and the names of built-in types and functions are not declared again. No two variables of a module have the same `@group` and `@binding`. `const` takes a constant expression.
- **Expressions**: arithmetic, comparison, bitwise and shift operators, short-circuit `&&`/`||` on `bool`, constructors and explicit conversions (`f32(x)`, `vec3<f32>(a, b, c)`, `T()`), swizzle reads, single-component writes (`v.x = e`), and indexing of vectors, matrices and arrays.
- **Built-in functions**: a closed table. In every stage: `abs min max clamp saturate sign floor ceil round trunc fract mix step smoothstep select all any sqrt inverseSqrt pow exp exp2 log log2 sin cos tan atan atan2 length distance dot normalize`. Not in `@gui_fragment`: `asin acos cross reflect determinant transpose`, the derivative family (`dpdx dpdy fwidth` and their `Coarse`/`Fine` forms), `textureSample textureSampleLevel textureLoad textureDimensions textureNumLevels textureStore`, `arrayLength`, the `atomic*` functions, `workgroupBarrier` and `storageBarrier`. A built-in enters the `@gui_fragment` set only together with a `Q16.16` implementation and a stated error bound (section 2.5).
- **`@gui_fragment` contract**: `in_uv` is the pixel centre, `((x + 0.5) / rect_px.x, (y + 0.5) / rect_px.y)` with `y` down, for integer pixel `(x, y)` of a `rect_px.x` by `rect_px.y` target, each at most `8,192`. The shader always draws an axis-aligned, unscaled target, which is composited afterwards (as an `ExternalSurface` on the GPU path, and on the CPU path as the page the toolkit submits with an `AtlasBlit`); one pixel is therefore `1 / rect_px` in `in_uv`, and antialiasing widths are computed from that. The derivative functions are rejected in this stage, because a four-lane CPU kernel has no `2 x 2` quad and GPUs differ in how they compute them. `discard` is rejected: return `vec4<f32>(0.0)`. `time_s` is the caller's animation clock reduced modulo `4,096` seconds, so it is exact to `1/65,536 s` in `Q16.16` and to `0.25 ms` in `f32`. `params` is one uniform struct of at most `1,024` bytes built from `f32`, `i32`, `u32`, their vectors, `matCxR<f32>` and fixed arrays of those; a member may carry `@range(lo, hi)`. The result is premultiplied, sRGB-encoded RGBA in `[0, 1]`: values outside are clamped, and each channel is quantised as `floor(c * 255 + 0.5)`.

### 2.2 Four Mandatory IR Safety & Termination Passes (`src/sema_safety/*`)

Every `NpkShaderIR` module MUST pass all four safety transformations before reaching any backend emitter:

1. **Pass S1 — Automatic Array & Texture Bounds-Clamping (`Tint` / `Naga` Robustness Injection)**:
   - Because core Vulkan `robustBufferAccess` allows OOB writes to corrupt sibling fields within the same buffer and mobile drivers frequently misimplement `VK_KHR_robustness2` ([Vulkan Robustness Guide](https://docs.vulkan.org/guide/latest/robustness.html)), `npkshader` clamps every dynamic index directly in typed `NpkShaderIR`:
     - Fixed `array<T, N>`: `idx_safe = u32(clamp(idx, 0, N - 1))` for a signed index (a negative index reads element `0`), `min(idx, N - 1u)` for an unsigned one.
     - Runtime `array<T>`: `len = arrayLength(&buf); idx_safe = min(u32(max(idx, 0)), len - 1u)` inside a structured `if (len > 0u)`. When `len == 0u` the access itself is skipped: a read yields the zero value and a write is dropped, because element `0` of an empty array is out of bounds too (`clamp_shader_array_index`, Section 7, answers `0` for `len == 0` and says the caller must skip).
     - Dynamic component and column indices of vectors and matrices (`v[i]`, `m[i]`) clamp like fixed arrays: `OpVectorExtractDynamic` with an out-of-range index has an undefined result.
     - `textureLoad(tex, coord, level)`: clamps `level` to `[0, textureNumLevels(tex) - 1]` and `coord` to `[0, textureDimensions(tex, level_safe) - 1]` using explicit IR type casts (avoiding `naga` `#10037`'s backend overload mismatch!).
2. **Pass S2 — Static Loop-Bound & GPU TDR Watchdog Guard**:
   - Infinite shader loops hang the GPU until the OS triggers a Timeout Detection and Recovery (TDR) reset (`VK_ERROR_DEVICE_LOST`), disrupting every GPU window on the desktop.
   - `NpkSL` requires every loop to be either canonical or annotated. Canonical means exactly `for (var i: T = C0; i REL C1; STEP)` with `T` `i32` or `u32`, `REL` one of `< <= > >= !=`, `STEP` one of `i += C2`, `i -= C2`, `i++`, `i--`, the three `C` constant expressions, `C2 > 0`, no assignment to `i` in the body, and a trip count the compiler computes exactly (`!=` only when `C1 - C0` is a multiple of the step). Every other loop needs `@max_trips(N)` (`N <= 65,536`; `N <= 256` in `@gui_fragment`) and is lowered with a trip counter and `if (_npk_trip >= N) { break; }` at the head of its body. Where the source leaves the loop only by `return`, the function returns a zero value after that.
   - A bound per loop does not bound the work: three nested `65,536`-trip loops are `2^48` iterations. The pass also computes each entry point's worst-case total trips (the sum over its loops of the product of the bounds of the loops that enclose them, callees counted once per call site) and rejects the module above `ShaderLimits.max_total_trips`: `16,777,216` for `@vertex`, `@fragment` and `@compute`, and `1,024` for `@gui_fragment`, whose CPU kernel runs all four lanes for the worst case among them. Both are ceilings on worst-case work that the CLI can lower; they are not performance targets.
3. **Pass S3 — W3C WGSL Uniformity Graph Verifier**:
   - Builds the static control-flow + data-flow uniformity lattice (`Uniform` < `NonUniform`). Non-uniform sources are every entry-point `@builtin` input except `workgroup_id` and `num_workgroups` (and, with subgroups in a compute stage, `subgroup_size` and `num_subgroups`), every user `@location` input, and loads from read-write storage, `workgroup`, or read-write storage textures.
   - Rejects at compile time any collective or quad-derivative op (`dpdx`, `dpdy`, `fwidth`, implicit-LOD `textureSample`, `workgroupBarrier`, `storageBarrier`) reachable under `NonUniform` control flow (`verify_shader_safety_node`). `@gui_fragment` has none of these operations (section 2.1), so the pass has nothing to reject there.
4. **Pass S4 — Division-by-Zero, `INT32_MIN / -1` & Shift-Width Sanitizer**:
   - SPIR-V `OpSDiv` / `OpUDiv` / `OpShiftLeftLogical` exhibit undefined behavior on zero divisors, `-2147483648 / -1`, or shift counts `>= 32`, and HLSL `FXC`/`DXC` rejects provable dynamic zero divisions (`X4010`).
   - `npkshader` lowers integer `/` and `%` through `sanitize_wgsl_sdiv_i32` / `udiv` (`a / 0 -> a`, `INT32_MIN / -1 -> INT32_MIN`, `a % 0 -> 0`, `INT32_MIN % -1 -> 0`) and masks all shift RHS operands with `& 31u`!
   - `OpConvertFToS` and `OpConvertFToU` are undefined for NaN and for values outside the target range. `i32(f)` and `u32(f)` are lowered as WGSL defines them, with the value clamped to the target range before the conversion; NaN gives `0` through an explicit `OpIsNan` select (WGSL leaves that case open; `0` is this document's choice).
   - In `@gui_fragment` only, float built-ins whose result is undefined outside a domain are pinned, so the GPU and the CPU kernel compute the same function: `clamp(x, lo, hi)` is emitted as `min(max(x, lo), hi)`; `smoothstep(e0, e1, x)` as `t = saturate((x - e0) / (e1 - e0)); t * t * (3 - 2 * t)` with `e0 == e1` behaving as `step(e0, x)`; and `normalize` of a zero vector, `inverseSqrt(x)` and `log(x)` for `x <= 0`, `sqrt(x)` for `x < 0`, and `pow(x, y)` for `x < 0` (or `x == 0` with `y <= 0`) give `0` by an explicit select. The other stages keep WGSL's indeterminate results and pay for no selects.

### 2.3 Six Real 2025–2026 Shader-Compiler CVEs and How `npkshader` Avoids or Contains Them

| CVE / Incident | Affected Compiler | Root Cause | `npkshader` Answer |
| :--- | :--- | :--- | :--- |
| **`CVE-2026-40393`** *(Apr 2026, CVSS 8.1)* | **Mesa** (`< 25.3.6` / `< 26.0.1`) | Out-of-bounds access in WebGPU handling: the size of a stack allocation (`alloca`) depends on untrusted input (`CWE-787`). The CVE record says no more than that; the struct-field-count and `NIR` detail comes from the linked write-up ([ZeroPath](https://zeropath.com/blog/cve-2026-40393-mesa-webgpu-out-of-bounds-write)) and the record does not confirm it. | No allocation in the compiler is sized by an unchecked count taken from the source: `max_struct_fields <= 128`, `max_ast_depth <= 64` and `max_ir_nodes <= 65,536` are checked before the arena grows. |
| **`CVE-2026-14423`** *(Jul 2026, CVSS 9.6)* | **Chrome `Tint`** (`< 150.0.7871.46`) | Type confusion (`CWE-843`) reachable from a crafted page -> sandbox escape ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-14423)). | Sum-typed Nitpick `enum:IrInst` (`pick` exhaustive matching, zero `reinterpret_cast` or C++ RTTI pointer downcasts) + inter-pass `verify_ir_types`. |
| **`CVE-2026-14392`** & **`CVE-2026-79239`** *(Jul–Aug 2026)* | **Chrome `Tint`** | OOB write (`14392`, CVSS 9.6) and, on Android, OOB read (`79239`, Low severity) in the runtime shader compiler ([SentinelOne](https://www.sentinelone.com/vulnerability-database/cve-2026-14392/)). | Bounds-checked Nitpick slices + **strictly AOT build-time execution** (zero runtime shader compiler inside `npkvk_drv` or `npkgui`!). |
| **`CVE-2025-6558`** *(Jul 2025, **CISA KEV**)* | **Chrome `ANGLE`** | Insufficient frontend validation forwarding hostile constructs to backend driver translator ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2025-6558)). | Strict 4-pass frontend sanitizer + `npkvulkan::validate_spirv_module` double-gate before SPIR-V ever touches a vendor ICD. |
| **`CVE-2026-9034`** *(Sep 2026, CVSS 7.8)* | **Arm Mali** Bifrost / Valhall / 5th Gen userspace driver (`r42p0–r55p0`) | Use-After-Free reachable through valid GPU processing, WebGL and WebGPU included; fixed in `r56p0` ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-9034)). | No shader form avoids it, since valid work reaches it. The userspace driver runs inside the supervised `npkvk_drv` child (`D-149`), so a hit costs that process, and `npkrender-scene` fails over to `npkrender-fb`; the driver update is the fix. |

Checked against the CVE record on 2026-12-27: `CVE-2026-40393`, `CVE-2026-14423`, `CVE-2026-14392`, `CVE-2026-9034`. Not checked: `CVE-2026-79239` (unverified id) and the issue numbers this document cites (`wgpu#4522`, `naga#10037`). None of them carries a requirement: every gate in section 6 states its input as something the team writes itself.

### 2.4 SPIR-V 1.6 Emission Rules (`PORT-SHD-06`)

One module per shader source, valid for Vulkan 1.3 and 1.4 alike. The emitter writes into eleven section buffers and concatenates them, so the logical layout of SPIR-V §2.4 holds by construction.

- **Header and preamble**: magic `0x07230203`, version `0x00010600`, generator `0` (as `npkvulkan` §4.3), bound, schema `0`. `OpCapability Shader`, plus `ImageQuery` when `textureDimensions` or `textureNumLevels` is used, `DerivativeControl` when a `Coarse` or `Fine` derivative is, and `DemoteToHelperInvocation` when `discard` is. No `OpExtension`: everything used is core in 1.6. `OpExtInstImport "GLSL.std.450"`, `OpMemoryModel Logical GLSL450`.
- **Entry points**: execution models `Vertex`, `Fragment`, `GLCompute`. Since SPIR-V 1.4 the `OpEntryPoint` interface lists every module-scope variable that the entry point's call tree references, of any storage class, each once; listing only `Input` and `Output` variables is the 1.3 rule and fails validation here. Execution modes: `OriginUpperLeft` on every fragment entry point, `DepthReplacing` when `frag_depth` is written, and for compute `OpExecutionModeId` with `LocalSizeId` and three `u32` constants (this needs `maintenance4`, which Vulkan 1.3 requires). Entry-point parameters and results become individual `Input` and `Output` variables; the SPIR-V entry function takes and returns nothing.
- **`@gui_fragment`**: emitted as a `Fragment` entry point `main` with `in_uv` at `Location 0`, `rect_px` and `time_s` in a push-constant block (`vec2<f32>` at offset `0`, `f32` at offset `8`), `params` as a uniform block at set `0`, binding `0`, and one `vec4<f32>` output at `Location 0`. The bundle also carries the matching vertex module: one triangle that covers the target, generated from `vertex_index`, with `in_uv` interpolated so that it equals the pixel centre of section 2.1. `npkrender-gpu` needs no shader of its own to run a custom widget: it creates a custom pipeline from the bundle's two modules (`gpu_custom_pipeline_create`, `PORT-GPU-06`).
- **Types and constants**: scalar, vector, matrix, pointer and function types are declared once each (SPIR-V forbids duplicate non-aggregate types); structs and arrays used in blocks are declarations separate from undecorated ones. `OpConstant`, `OpConstantComposite`, `OpConstantTrue`, `OpConstantFalse` and `OpConstantNull` only: no `OpSpecConstant*`, no `OpUndef`.
- **Decorations**: `Block` on the struct of every uniform, storage and push-constant variable; storage buffers use storage class `StorageBuffer`, never `BufferBlock`; `Offset` on every member; `ArrayStride` on every array inside a block; `ColMajor` and `MatrixStride` on matrix members; `DescriptorSet` and `Binding` on resource variables; `NonWritable` on `var<storage, read>`; `Location`, `Index` (for `@blend_src`), `BuiltIn`, and `Flat` on integer fragment inputs. A `bool` never appears in a block (section 3).
- **Functions and control flow**: every `var` is a `Function`-storage `OpVariable` in the first block of its function, read with `OpLoad` and written with `OpStore`; a `let` is the value itself, since the IR is already in SSA form, and the emitter produces no `OpPhi`. SPIR-V indexes a value with constants only, so an array or matrix value read with a dynamic index is read from the variable it was loaded from when nothing can have changed it, and from a temporary otherwise. Selections carry `OpSelectionMerge`, loops carry `OpLoopMerge` with a continue target, and blocks are written so that each precedes the blocks it dominates. `discard` is `OpDemoteToHelperInvocation`, which is what WGSL's `discard` means, and the demoted invocation goes on at the end of the enclosing `if` or `switch` arm; `OpKill` is not emitted. A texture and a sampler are separate variables combined by `OpSampledImage` in the block that uses the result. Texture and sampler values are never function arguments: a helper that takes them is emitted once for each distinct set of resources it is called with, bound to their variables.
- **Checks on the input**: the emitter re-runs `verify_ir_module` and refuses IR that skipped a safety pass (an integer division, shift, float-to-int conversion or dynamic index without the flag of pass S1 or S4, or a loop without a bound from pass S2), an entry-point input or output without a location or built-in, and a derivative, atomic, barrier, storage texture or `var<workgroup>` in a stage that does not have it.
- **Device features**: a module can need `maintenance4` (compute), `shaderDemoteToHelperInvocation` (`discard`), `shaderZeroInitializeWorkgroupMemory` (`var<workgroup>`, whose variables carry an `OpConstantNull` initializer) and, under the `scalar` layout, `scalarBlockLayout`. Vulkan 1.3 requires the first three of every device, but the application must enable them.
- **Debug information**, only on request (`emit_spirv_1_6_debug_words`): `OpName` and `OpMemberName` for everything the source names, an `OpLine` with line and column where the source position changes, and `OpString` and `OpSource` with the name and the text of each source file. Its ids are the last ones, so a module stripped of these instructions is the module without them, word for word but for the id bound. An `OpLine` holds until the next one or the end of its block, and none stands between a merge instruction and its branch.
- **Limits**: at most `4,194,303` ids and `1,048,576` words (`npkvulkan`'s caps). A module that would exceed either fails with `EShdModuleTooLarge` and is not emitted.

### 2.5 The `Q16.16` CPU Kernel: Numeric Contract, Vectorisation and Parity (`PORT-SHD-10`, `PORT-SHD-14`, `PORT-SHD-15`)

A `@gui_fragment` shader has two meanings, `f32` on the GPU and `Q16.16` on the CPU. They cannot be equal, so this section fixes what the CPU side computes and what is promised between the two.

- **One arithmetic, three users**: `src/rt/q16_rt.npk` (`PORT-SHD-14`) defines every `Q16.16` operation once, in a scalar form and a four-lane form that are bit-identical to each other. The constant folder, the IR interpreter and the generated kernels all call it; none carries a copy. Generated `*_cpu_fb.npk` modules import it (the CLI takes the import path), so a consumer links `npkshader`'s runtime module and nothing else of the compiler.
- **Representation**: `f32` is `int32` `Q16.16` (range `[-32768, 32768)`, step `1/65,536`), `i32` and `u32` are themselves, `bool` is a lane mask of `0` or `-1`. Lanes are pixels: a `vec4<f32>` is four `simd<int32, 4>` values, one per component, so swizzles, constructors and component writes rename values and never permute lanes. That is why the absence of shuffles in Nitpick's `simd` costs nothing here.
- **No trap can be reached**: a trap in a kernel ends the application through `failsafe` at the moment it is failing over. Lane `+`, `-` and `*` trap on overflow in Nitpick, so the runtime uses only `+%`, `-%`, `*%`, shifts and the binary bitwise operators on lanes, widens to `simd<int64, 4>` for products and quotients, and saturates the result to the `int32` range. Division goes through the runtime, which replaces a zero divisor before dividing and then selects the saturated result (`x / 0` is the largest, the smallest or `0` by the sign of `x`). Float infinities and NaN have no counterpart: the CPU value is the saturated one.
- **Selection without a select instruction**: `simd` comparisons yield `simd<bool, 4>`, but there is no blend, no unary `~` on lanes and no operator on `bool` lanes (all three checked against the installed compiler). A mask is `0 -% (cmp => simd<int32, 4>)` and a select is `(a & m) | (b & (m ^ ones))`.
- **Control flow**: `if`/`else` and `switch` evaluate every arm and select by mask, which is sound because the stage has no side effects. A loop runs until no lane is active or its bound is reached, with a per-lane active mask that freezes finished lanes; `break`, `continue` and `return` clear mask bits. Lookup tables (`sin`/`cos`, `exp2`/`log2`, from which `pow`, `exp` and `log` are built) are read lane by lane, four scalar indexings rebuilt with `simd(a, b, c, d)`; there is no gather.
- **Accuracy of the runtime** against the exact real result, for arguments in range: `+` and `-` exact; `*` and `/` rounded to nearest; `sqrt`, `length` and `distance` within `1` step; `sin` and `cos` within `2` steps for any argument (the angle is reduced modulo `2*pi` in 64 bits); `atan` and `atan2` within `4` steps; `inverseSqrt`, `normalize`, `exp2`, `log2`, `exp`, `log`, `pow` and `tan` within the larger of `4` steps and `2^-12` relative. `length` and `dot` accumulate squares in `int64` (`Q32.32`), which holds up to four components of magnitude below `16,384` without overflow; larger inputs saturate.
- **What does not carry over**: any value that needs more range or precision than `Q16.16` has. The usual cases are hash-style noise (`fract(sin(x) * 43758.5453)`), the product of two pixel-scale quantities kept as an intermediate (`p.x * p.y` with both near `8,192`), and long accumulations. The compiler runs an interval analysis over the IR (`src/backends/cpu_range.npk`), starting from the input ranges of section 2.1 and the `@range(lo, hi)` of each `params` member (default: the whole `Q16.16` range), and reports every operation whose result interval leaves the representable range as `WShdCpuRange` with its span, unless every use limits the value anyway. Saturation is then harmless: `saturate`, `min`, `max` and `clamp`, a comparison or `step` with a value in range, `exp`, `atan`, and the output pixel itself. Without that exception every antialiased edge would be reported, because `smoothstep` divides by the width of the edge, which no interval can tell from zero, and saturates the quotient at once; class A would then be empty. Loops are run trip by trip up to their bound, calls in place. A shader too large to run through (4,000,000 steps) is reported as unchecked, which `--deny=cpu-range` refuses too. `--deny=cpu-range` makes the report an error; the stdlib is built with it.
- **Kernel interface**: for a shader `name` the module exports `eval_<name>_tile_q16(uint8[]:dst, int64:stride_bytes, int32:x0, int32:y0, int32:w, int32:h, int32:rect_w, int32:rect_h, int32:time_q16, <Name>ParamsQ16:params)`. It writes `w * h` pixels of `Bgra8Premul`, rows `stride_bytes` apart, for pixels `x0 .. x0 + w` by `y0 .. y0 + h` of a `rect_w` by `rect_h` target. It checks once on entry that `0 <= x0`, `x0 + w <= rect_w <= 8,192`, the same for `y`, and that `dst` reaches the last row, and fails with `EShdKernelSpan` otherwise. Rows are processed four pixels at a time; a tail of one to three pixels is computed as a full group and only the valid lanes are stored. `<Name>ParamsQ16`, and the function `<name>_params_to_q16` that fills it from the `f32` reflection struct (each member clamped to its `@range`, NaN to `0`), are generated in `*_refl.npk`. That conversion, once per draw, is the only float code on the CPU path. A shader without a `params` argument has a kernel without one. `EShdKernelSpan` is declared in `q16_rt.npk`, so that every kernel fails with the same error, and each kernel module exports it again.
- **What has no kernel**: a module with an entry point other than `@gui_fragment`, and a `@gui_fragment` function that reads a uniform or push-constant variable other than its `params` (`EShdUnsupported`); a kernel whose variables would take more than `256 KiB` of stack (`EShdLimit`).
- **How the kernel reaches the screen**: `*_cpu_fb.npk` is ordinary Nitpick source that the application compiles in. `npkrender-fb` has no hook for it and, under `--extra-picky=no-wildx`, nothing can be loaded at run time. The toolkit (`npkgui`, `custom_shader_widget_mux`) owns a page of `Bgra8Premul` pixels for the widget, calls `eval_<name>_tile_q16` to fill it, whole or tile by tile, and submits the page to the renderer with an `AtlasBlit`. The kernel writes through a borrowed slice, and a borrow cannot cross a thread spawn (`CONCURRENCY_REFERENCE.md` §5.1), so a page is filled by the thread that owns it. `npkshader` starts no thread, and the cost below is a single-thread cost.
- **Parity that is promised** (`AT-SHD-18`), measured on `lavapipe` against the kernel, by shader class. Class A, continuous output (every edge antialiased over at least one pixel, no `WShdCpuRange` report): every channel of every pixel within `3` of the GPU value, and `PSNR >= 46 dB`; the two conditions are independent and both must hold. Class B, output with hard thresholds (`step`, `floor`, `fract`, a comparison that selects between colours): a pixel may differ by more than `3` only if the GPU image has a channel difference above `32` inside its `3 x 3` neighbourhood, that is, it sits on an edge that moved by less than a pixel, and such pixels are at most `2%` of the image. Class C, any shader with a `WShdCpuRange` report: no promise; the kernel still compiles, cannot trap, and renders the saturated arithmetic. The five stdlib shaders are class A by construction. On hardware GPUs the comparison is informative only, since Vulkan permits errors in `sin`, `cos`, `pow`, `exp` and `log` far larger than one `f32` step.
- **Cost**: the kernel is a fallback, not a second fast path. Baseline x86-64 has no lane-wide 64-bit multiply, so a `Q16.16` product is several vector instructions, and a shader with tens of products per pixel is expected to cost on the order of `100 ns` per pixel. The corpus and test shaders of `WP-SHD-15` measured between `7` (one colour) and `680` (a 16-trip distance-field loop) `ns` per pixel at `-O2`, and those of the stdlib between `190` and `480`; `AT-SHD-27` records a measurement for each stdlib shader. A widget that animates a large area must expect a lower frame rate after failover.

### 2.6 Who Validates SPIR-V

`npkvulkan` owns the validator. `validate_spirv_module` (`PORT-VK-05`) runs on every module before it reaches the driver process, whatever produced it, and `npkshader`, a Tier 0 library, cannot import it. `npkshader` does not write a second one. The emitter checks its own output for the faults an emitter can have: every instruction's word count matches its operands, every id is below the bound and defined once, the section order holds, and the module is within the limits of section 2.4. That self-check is a subset of `npkvulkan` §4.3 and must stay one. Neither checks semantic validity (types, decorations, the Vulkan environment rules). That is established by `spirv-val --target-env vulkan1.3` (with `--scalar-block-layout` for the `scalar` layout) over the corpus where the tool is installed (the test prints a skip line where it is not, and `roadmap/MILESTONES.md` must record one run with it before sign-off), and by `lavapipe` creating a pipeline from every module once `npkvulkan` exists (`AT-SHD-13`).

### 2.7 Build Order, Generated Modules and Hot Reload

- **Host tool first**: `npkshaderc` is built from this repository alone, before any repository that holds `.npksl` sources. Its Nitpick outputs (`*_spv.npk`, `*_refl.npk`, `*_cpu_fb.npk`) are ordinary source files of the consumer. A consumer either generates them in its build, or checks them in and runs `npkshaderc --check`, which regenerates in memory and fails if a file on disk differs by a byte. `npkrender-gpu`'s built-in shaders (`PORT-GPU-05`) are assembled by hand with `npkvulkan`'s `SpirvBuilder` (`PORT-VK-05`) and do not need this tool. When Wave `F1` ports them to `NpkSL` (`WP-F1I-03`), checked-in generated modules with `--check` keep `npkrender-gpu` buildable with the compiler alone.
- **No shader compiler in shipped applications**: the library entry point `compile_npksl_to_bundle` is a pure function and could run anywhere, but applications ship generated modules. Only developer tools (`npkforge`, `npktest-ui`) link the compiler.
- **What hot reload can be**: `--extra-picky=no-wildx` forbids executable memory, so a regenerated `*_cpu_fb.npk` or `*_refl.npk` cannot be loaded into a running process: nothing is loaded at run time, by any route. After an edit in the IDE: (1) the SPIR-V is recompiled in process, validated and swapped into a new pipeline, live; (2) the CPU path is previewed by the IR interpreter `interp_gui_fragment_tile_q16` (`PORT-SHD-15`), which calls the same `Q16.16` runtime as the generated kernel and is bit-identical to it (`AT-SHD-26`), only slower; (3) the compiled kernel, and any change to the layout of `params`, take effect when the application is rebuilt and restarted. The preview pane owns its own parameter block, built from the reflection data in the new bundle, so a layout change is previewed there and nowhere else. `AT-F4I-12` in `npkgui` is to be read as these three cases.

---

## 3. Multi-API Memory Layout & Coordinate Reconciliation Matrix

`place_vector_member` (`PORT-SHD-05`, proven `SAFE` in Section 7) computes exact field offsets and padding across all three GPU layout standards and verifies them in the generated `*_refl.npk` Nitpick host bindings:

| Shader Type | Vulkan 1.4 `scalarBlockLayout` (`Align / Size`) | WGSL / `std430` (`Align / Size`) | HLSL `cbuffer` Rule | MSL (`npkmetal`) Emission Rule |
| :--- | :---: | :---: | :--- | :--- |
| `f32`, `i32`, `u32`, `bool` | `4 / 4` | `4 / 4` | `4 / 4` (`bool` emitted as `uint32` on host!) | `float`, `int`, `uint` (`bool` mapped to `uint` in host buffers!) |
| `vec2<f32>` | `4 / 8` | `8 / 8` | `4 / 8`, bumps to next 16B row if `row_off > 8` | `packed_float2` (scalar) or `float2` (`std430`) |
| **`vec3<f32>`** | **`4 / 12`** | **`16 / 12`** | **`4 / 12`, bumps to next 16B row if `row_off > 4`!** | **`packed_float3` + explicit `_pad` (`metal::float3` is 16B!)** |
| `vec4<f32>` | `4 / 16` | `16 / 16` | `16 / 16` | `packed_float4` (scalar) or `float4` (`std430`) |
| `mat4x4<f32>` | `4 / 64` | `16 / 64` | `16 / 64` (4 $\times$ 16B columns) | `packed_float4[4]` (scalar) or `float4x4` (`std430`) |

`std140` takes the `std430` alignments of vectors (`vec2` `8`, `vec3` and `vec4` `16`) and additionally rounds the alignment and stride of arrays, matrices and nested structs up to `16`; it has none of the HLSL row-straddle bumping.

Which rule applies where:

- **Bundle layout `scalar`** (the default): every block uses scalar layout. It needs the device feature `scalarBlockLayout`, which Vulkan 1.4 requires and Vulkan 1.3 leaves optional. The bundle header records the layout, and `npkvulkan` must refuse a `scalar` bundle on a device without the feature.
- **Bundle layout `std`** (`--layout=std`): uniform blocks use `std140`; storage blocks and the push-constant block use `std430`. Valid on every Vulkan 1.3 device.
- One layout per bundle. The SPIR-V `Offset`, `ArrayStride` and `MatrixStride` decorations and the generated host structs come from the same `StructLayoutPlan`, so they cannot disagree.
- In every layout: matrices are column-major, each column laid out as a vector; an array's stride is its element size rounded up to the element alignment (and to `16` under `std140`); a struct's size is rounded up to its alignment. A `bool` member of a block is a `u32` in the SPIR-V as well as on the host, read with `!= 0u` and written as `0u` or `1u`: SPIR-V gives `OpTypeBool` no bit pattern and does not allow it in externally visible storage.
- The HLSL `cbuffer` and MSL columns belong to the deferred back ends. `place_vector_member` keeps mode `3` as a checked contract, but `solve_module_layouts` implements only the `scalar`, `std430` and `std140` rules in the first release.
- Generated host structs are built from 4-byte scalars only (`flt32`, `int32`, `uint32`, the `_pad` members included), alone, in arrays, or in structs made of the same, so Nitpick's natural struct layout has no hidden padding. A vector is `T[N]`; a matrix, and an array of anything but structs, is one flat array of its words with the strides published as constants; an array of structs is an array of the host struct. `#[derive(Copy)]` refuses an array of structs, so such a struct carries `impl:<Name>:Copy = { };` instead. Nitpick has `#size_of` but no offset query, and `assert_static` is a statement, so the module has a function `<module>_layout_holds` with `assert_static(#size_of<T>() == N)` for each struct (the compiler checks it whether or not it is called) and publishes the member offsets as constants taken from the layout plan. A struct that is laid out differently as a uniform and as a storage block under `std` becomes `<Name>Std140` and `<Name>Std430`.
- Generated names are the shader's. A struct or member whose name is a Nitpick keyword, or a struct named like a prelude type, gets the suffix `_`; if two names still meet, generation fails with `EShdUnsupported`. The binding table lists every declared binding, with the stages of all entry points of the module, so neither changes when only a function body does.
- `<Name>ParamsQ16` holds the members in declaration order without padding (`f32` as `Q16.16`, `i32` and `u32` unchanged, matrices column by column). Read as `int32` words it is the parameter block of `interp_gui_fragment_tile_q16`.

---

## 4. Repository Layout & Frozen 15-Port Contract (`PORT-SHD-01..15`)

Aligning directly with `research/`, `roadmap/`, and `src/` in `shaglama/npkshader` (`d73e5f1`):

```
npkshader/
├── LICENSE                                  # Existing Apache-2.0 (commit d73e5f1)
├── README.md                                # NpkSL language reference, AOT pipeline & @gui_fragment SIMD guide
├── nitpick.toml                             # 100% pure Nitpick (--extra-picky=no-wildx); a leaf: no dependency on another repository of the stack
├── research/
│   └── NPKSHADER-MASTER-BLUEPRINT.md        # This master blueprint
├── roadmap/
│   ├── MILESTONES.md                        # Track A..F parallel execution checklist & CVE/DarthShader fuzz log
│   └── PERF-BASELINE.md                     # WP-SHD-30: reference machine and the recorded figures of AT-SHD-27
├── scripts/
│   ├── build.sh                             # npkc --extra-picky=no-wildx static builder (lib + npkshaderc CLI)
│   ├── verify_seed.sh                       # Phase-0 seed -O0/-O2 parity + NIKOS SAFE gate
│   ├── gen_q16_vectors.py                   # WP-SHD-33: writes tests/golden/q16_rt_vectors.npk from exact rational arithmetic (run by a developer, output checked in)
│   ├── gen_stdlib_ui.py                     # WP-SHD-16: writes src/api_cli/stdlib_ui_sdf.npk from the shaders in src/api_cli/stdlib_ui (`--check`: compares)
│   └── run_cross_target_ci.sh               # Compiles the 40-shader corpus -> SPIR-V (lavapipe, once npkvulkan exists) + CPU kernels
├── src/
│   ├── contracts/
│   │   ├── ast_types.npk                    # PORT-SHD-01: ShaderStage (Vertex, Fragment, Compute, GuiFragment), ScalarKind, ShaderTypeId, BindingSlot, ShaderLimits, ShaderSourceSet, ShaderDiag, EShd*
│   │   ├── block_order.npk                  # Shared by the back ends and the pruner: the order blocks are written in, and the constructs around them
│   │   ├── word_layout.npk                  # Shared by the constant folder and the CPU side: values as consecutive 32-bit words
│   │   └── shader_ir.npk                    # PORT-SHD-02: Arena-indexed NpkShaderIR, IrFunc, IrBlock (Structured If/Switch/BoundedLoop), IrInst, IrVerifier
│   ├── frontend/
│   │   ├── lexer_wgsl.npk                   # PORT-SHD-03: Zero-preprocessor UTF-8 NpkSL/WGSL lexer (exact span diagnostics, numeric suffixes i/u/f, attributes @group/@binding/@max_trips)
│   │   └── parser_ast.npk                   # PORT-SHD-03: Non-recursive bounded-depth (<= 64) parser & WESL-style static `@if(FEATURE)` / `import` module resolver
│   ├── sema_safety/
│   │   ├── typechecker.npk                  # PORT-SHD-04: Zero-implicit-conversion type checker, `@gui_fragment` purity gate, & AST -> NpkShaderIR lowerer
│   │   ├── uniformity_loops.npk             # PORT-SHD-04: Pass S2 (static trip-count & TDR loop guard) + Pass S3 (W3C WGSL Uniformity lattice verifier)
│   │   ├── bounds_arith_sanitize.npk        # PORT-SHD-04: Pass S1 (clamp_shader_array_index & textureLoad clamp) + Pass S4 (sanitize_wgsl_sdiv_i32 & shift & 31u)
│   │   ├── entry_interface.npk              # WP-SHD-29: what an entry point may take, give and do in its stage
│   │   ├── const_fold_q16.npk               # WP-SHD-24: Deterministic constant folder: exact f32 folding for SPIR-V, q16_rt folding for the CPU kernel
│   │   ├── eval_ops.npk                     # WP-SHD-24: What one IR operation gives on known operands; the interpreter (WP-SHD-34) runs on it
│   │   ├── f32_exact.npk                    # WP-SHD-24: Correctly rounded binary32 arithmetic on bit patterns, in integers
│   │   ├── dead_binding_elim.npk            # WP-SHD-25: Unreachable-function eliminator & per-entry-point interface pruning (declared bindings stay in the reflection)
│   │   └── layout_solver.npk                # PORT-SHD-05: Struct/array layout engine (scalarBlockLayout, std430, std140, <=256B push_constant check; HLSL cbuffer and MSL packed rules deferred with their back ends)
│   ├── backends/
│   │   ├── emit_spirv_1_6.npk               # PORT-SHD-06: NpkShaderIR -> canonical SPIR-V 1.6 emitter (section 2.4) + emitter self-check (section 2.6); npkvulkan::PORT-VK-05 stays the validator
│   │   ├── emit_msl.npk                     # PORT-SHD-07 (deferred, Wave F2): NpkShaderIR -> Metal 3.x MSL emitter (cross-stage flattened [[buffer/texture/sampler(N)]] map, packed_float3 padding, NDC Y-flip option)
│   │   ├── emit_hlsl_sm6.npk                # PORT-SHD-08 (deferred, Wave F2): NpkShaderIR -> Direct3D 12 HLSL SM 6.x emitter (register(b/t/u/s, spaceG), RootConstants, cbuffer padding, NDC Y-flip option)
│   │   ├── emit_npk_reflection.npk          # PORT-SHD-09: Emits `*_refl.npk` Nitpick host structs (#[derive(Copy)], explicit _pad bytes, offset static asserts, descriptor table metadata)
│   │   ├── spirv_disasm_debug.npk           # WP-SHD-23: SPIR-V 1.6 text disassembler & OpLine source-map annotator
│   │   ├── spirv_ops.npk                    # Shared by the emitter and the disassembler: SPIR-V numbers and the operands of each opcode
│   │   ├── f32_text.npk                     # WP-SHD-23: decimal text of an f32 from its bits
│   │   ├── emit_cpu_simd_fb.npk             # PORT-SHD-10: Compiles `@gui_fragment` NpkShaderIR -> zero-float `Q16.16` `simd<int32,4>` `.npk` tile kernel that the application compiles in and the toolkit calls on failover
│   │   ├── cpu_range.npk                    # PORT-SHD-10: Interval analysis of `@gui_fragment` functions that reports `WShdCpuRange` / `EShdCpuRange` (section 2.5)
│   │   ├── text_out.npk                     # Shared by everything that writes text
│   │   └── interp_q16.npk                   # PORT-SHD-15: NpkShaderIR interpreter over the same Q16.16 runtime (hot-reload preview, oracle for the generated kernels)
│   ├── rt/
│   │   └── q16_rt.npk                       # PORT-SHD-14: The Q16.16 numeric runtime, scalar and 4-lane, imported by generated kernels, the interpreter and the constant folder
│   ├── seed/
│   │   └── npkshader_seed.npk               # Phase-0 executable contract & NIKOS proof harness (Section 7)
│   └── api_cli/
│       ├── npkshd_format.npk                # PORT-SHD-11: the `.npkshd` bundle, byte by byte: XXH64, writer, loader
│       ├── compiler_driver.npk              # PORT-SHD-11: Programmatic `compile_npksl_to_bundle` API, `*_spv.npk` writer + `.npkshd` binary package writer/loader (`XXH64` verified)
│       ├── stdlib_ui/*.npksl                # WP-SHD-16: The UI shaders: `color_picker` (HSV and OKLCH), `canvas_grid`, `sparkline`, `shimmer`, `gauge`
│       ├── stdlib_ui_sdf.npk                # PORT-SHD-12: The same five embedded as strings, written by scripts/gen_stdlib_ui.py
│       ├── shader_analysis.npk              # WP-SHD-29, WP-SHD-18: everything a shader's author can be told, before anything is written; CompileOptions
│       ├── ide_lsp_diagnostics.npk          # WP-SHD-29: in-memory check_npksl_diagnostics for npkforge
│       └── npkshaderc_main.npk              # PORT-SHD-13: Turnkey `npkshaderc` CLI tool integrated with `npkmake` & `npkforge` build tasks
└── tests/
    ├── corpus/                              # WP-SHD-06: 35 .npksl sources (8 vertex, 12 fragment, 5 @gui_fragment, 10 compute); with the 5 stdlib shaders they are "the 40-shader corpus"
    ├── golden/q16_rt_vectors.npk            # WP-SHD-33: generated (input, exact result) vectors for every q16_rt function
    ├── test_frontend_parser.npk             # Grammar conformance, implicit-promotion / #define / depth-65 / >128-field rejection
    ├── test_q16_rt.npk                      # WP-SHD-33: runtime accuracy against the vectors, scalar == 4-lane, no trap on any int32 input
    ├── golden/stdlib_ui/lavapipe.zip        # WP-SHD-16: the cases of AT-SHD-18 for the UI shaders, rendered once on lavapipe
    ├── golden/cpu_fb/lavapipe_49x27.zip     # WP-SHD-15: images of the corpus and test `@gui_fragment` shaders, rendered once on lavapipe from this repository's SPIR-V; the kernels are compared with them where there is no `npkvulkan`
    ├── test_interp_kernel_bitexact.npk      # WP-SHD-34: interpreter == generated kernel, byte for byte
    ├── test_safety_passes_cve.npk           # Tier 0, compile-only: CVE-2026-40393 (>128 fields), CVE-2026-14423, non-uniform dpdx/barrier rejection, unbounded-loop and total-trip rejection
    ├── test_safety_lavapipe.npk             # Needs npkvulkan: OOB dynamic array clamp, INT32_MIN/-1 div, @max_trips halt, executed on lavapipe
    ├── test_layout_cross_api.npk            # Tier 0: vec2/vec3/mat3x3/array/nested-struct offsets under scalarBlockLayout, std430, std140 against hand-written tables; generated *_refl.npk compiles
    ├── test_layout_lavapipe_roundtrip.npk   # Needs npkvulkan: struct fields round-trip bit for bit through lavapipe compute buffers
    ├── test_gui_frag_vk_fb_parity.npk       # Compiles `@gui_fragment` shaders -> runs SPIR-V 1.6 on Mesa Lavapipe AND calls the generated Q16.16 SIMD kernel directly -> asserts the class thresholds of section 2.5
    ├── test_msl_hlsl_golden_syntax.npk      # (deferred, Wave F2) Golden snapshots & structural checks of emitted MSL 3.x and HLSL SM 6.x
    ├── test_generated_npk_nikos.sh          # no-wildx + NIKOS gate over the generated *_refl.npk, *_spv.npk and *_cpu_fb.npk, and the trapping-operator scan
    ├── test_reproducible_aot_builds.npk     # Bit-identical outputs of 40 shaders across -O0/-O2 and three source-table orders
    ├── bench_compile_throughput.npk         # Compile lines/sec, front-end re-check latency & kernel ns-per-pixel benchmark (writes roadmap/PERF-BASELINE.md)
    ├── test_darthshader_ast_ir_fuzz.npk     # Dual grammar-mutating AST + type-preserving IR fuzzer (DarthShader methodology, 50,000 cases, 0 panics, 100% IrVerifier pass)
    ├── fuzz/npksl_gen.npk                   # WP-SHD-17: random valid NpkSL programs of every stage, also for AT-SHD-26
    ├── wp17_fuzz/language_rules.txt         # WP-SHD-17: programs that break one rule each, with the message they get
    └── golden/fuzz/exact_49x27.zip          # WP-SHD-17: random shaders of whole numbers with their lavapipe images
```

| Port ID | Module Path | Exported Contracts | Consumers |
| :--- | :--- | :--- | :--- |
| **`PORT-SHD-01`** | `src/contracts/ast_types.npk` | `ShaderStage`, `ScalarKind`, `ShaderType`, `BindingSlot`, `LayoutMode`, `ShaderLimits`, `ShaderSourceSet`, `ShaderDiag`, `EShd*` | All `npkshader` tracks |
| **`PORT-SHD-02`** | `src/contracts/shader_ir.npk` | `NpkShaderIR`, `IrFunc`, `IrBlock`, `IrInst`, `verify_ir_module` | `PORT-SHD-04..11` |
| **`PORT-SHD-03`** | `src/frontend/lexer_wgsl.npk`, `src/frontend/parser_ast.npk` | `tokenize_npksl`, `parse_npksl_module`, `resolve_static_if_imports` | `PORT-SHD-04`, `npkforge` syntax diagnostics |
| **`PORT-SHD-04`** | `src/sema_safety/typechecker.npk`, `src/sema_safety/uniformity_loops.npk`, `src/sema_safety/bounds_arith_sanitize.npk` | `lower_and_typecheck`, `verify_uniformity_and_loops`, `inject_bounds_and_div_sanitizers` | `PORT-SHD-11` |
| **`PORT-SHD-05`** | `src/sema_safety/layout_solver.npk` | `StructLayoutPlan`, `place_vector_member`, `solve_module_layouts` | `PORT-SHD-06..10`, `PORT-SHD-15` |
| **`PORT-SHD-06`** | `src/backends/emit_spirv_1_6.npk` | `emit_spirv_1_6_words`, `emit_spirv_1_6_entry_words`, `emit_spirv_1_6_debug_words`, `emit_gui_vertex_words` (validated SPIR-V 1.6 `uint32[]`); from `src/backends/spirv_disasm_debug.npk`, `disassemble_spirv` and `disassemble_source_line` | `npkvulkan` (`PORT-VK-05,09`), `PORT-SHD-11`, `npkforge` |
| **`PORT-SHD-07`** *(deferred, Wave `F2`)* | `src/backends/emit_msl.npk` | `emit_metal_msl_source` + `MslSlotMap` | Future `npkmetal` |
| **`PORT-SHD-08`** *(deferred, Wave `F2`)* | `src/backends/emit_hlsl_sm6.npk` | `emit_d3d12_hlsl_source` + `HlslRootSigDesc` | Future `npkd3d12` |
| **`PORT-SHD-09`** | `src/backends/emit_npk_reflection.npk` | `emit_nitpick_reflection_npk` (`*_refl.npk`: host structs, size assertions, offset constants, binding table, `<Name>ParamsQ16` and `<name>_params_to_q16`) | `npkrender-scene`, `npkgui`, user apps |
| **`PORT-SHD-10`** | `src/backends/emit_cpu_simd_fb.npk`, `src/backends/cpu_range.npk` | `emit_nitpick_cpu_simd_tile_npk` (`*_cpu_fb.npk`); the generated `eval_<name>_tile_q16`, with the signature of section 2.5, is the frozen part. `check_cpu_range` (called by `PORT-SHD-11` with `deny_cpu_range`) | `npkgui` (`custom_shader_widget_mux`), which fills a page with it and submits the page with an `AtlasBlit` |
| **`PORT-SHD-11`** | `src/api_cli/compiler_driver.npk`, `src/api_cli/ide_lsp_diagnostics.npk` | `CompileOptions`, `CompiledShaderBundle`, `compile_npksl_to_bundle`, `write_spv_npk_module`, `write_npkshd`, `load_npkshd`, `check_npksl_diagnostics`, `diagnostic_range` | `PORT-SHD-12`, `PORT-SHD-13`, `npkforge`, `npktest-ui` |
| **`PORT-SHD-12`** | `src/api_cli/stdlib_ui_sdf.npk`, `src/api_cli/stdlib_ui/*.npksl` | Pre-verified `@gui_fragment` UI widget shader library: `stdlib_ui_name`, `stdlib_ui_source`, `stdlib_ui_add` (into a `ShaderSourceSet`); the entry points and parameter structs `color_picker` / `ColorPickerParams`, `canvas_grid` / `CanvasGridParams`, `sparkline` / `SparklineParams`, `shimmer` / `ShimmerParams`, `gauge` / `GaugeParams` | `npkgui` custom controls & `npkforge` |
| **`PORT-SHD-13`** | `src/api_cli/npkshaderc_main.npk` | `npkshaderc` AOT command-line compiler | `npkmake` build system & CI |
| **`PORT-SHD-14`** | `src/rt/q16_rt.npk` | `q16_mul`, `q16_div`, `q16_sqrt`, `q16_sin`, `q16_cos`, `q16_atan2`, `q16_exp2`, `q16_log2`, `q16_pow`, `q16_inv_sqrt`, `q16_from_f32_clamped`, `q16_to_unorm8`, each with an `_x4` form over `simd<int32, 4>`; `q16_mask_x4`, `q16_select_x4`; what kernels need besides: checked integer division and shifts (`i32_div`, `u32_rem`, `i32_shl`, ...), `q16_normalize4`, reads and writes with an index per lane (`q16_gather_x4`, `q16_scatter_x4`), `q16_tile_ok`, `q16_pixel_centre`, `q16_store_bgra8_x4`, `EShdKernelSpan` | Generated `*_cpu_fb.npk` modules (in consumer repositories), `PORT-SHD-10`, `PORT-SHD-15`, `WP-SHD-24` |
| **`PORT-SHD-15`** | `src/backends/interp_q16.npk` | `interp_gui_fragment_tile_q16` (the arguments of `eval_<name>_tile_q16`, with the bundle's IR and a parameter block of `int32` words in place of the generated struct) | `npkforge` and `npktest-ui` shader preview, `tests/test_interp_kernel_bitexact.npk` |

What a consumer codes against, beyond the names above (every function returns a `Result`; errors are the `EShd*` set of `PORT-SHD-01`):

- **`PORT-SHD-11`**: `compile_npksl_to_bundle(ShaderSourceSet:sources, string:root_module, CompileOptions:opts)` gives a `CompiledShaderBundle`. `ShaderSourceSet` (declared in `PORT-SHD-01`, because the parser's import resolver needs it long before the driver exists) is a caller-filled table of `(module name, UTF-8 source)`: the library reads no file, and `import` resolves against that table only. `CompileOptions` carries the bundle layout (`scalar` or `std`), the push-constant cap (`256` or `128`), the target set, `ShaderLimits`, the flags for `@if`, `deny_cpu_range` and `debug_info` (names, lines and source text in the SPIR-V). The bundle holds the SPIR-V modules (one that all entry points share, and one for each `@gui_fragment`, since each of those is called `main`), the entry points, bindings and push constants in Vulkan's numbers, the text of the generated modules, the `.npkshd` file, and, with the CPU kernels, the IR the interpreter runs and the layout of its structs. In `*_spv.npk` the shared module is the constant `<BASE>_SPV`, that of a `@gui_fragment` `<ENTRY>_SPV`, and the vertex stage `GUI_VERTEX_SPV`. Diagnostics are a list of `ShaderDiag { severity, code, module_idx, line, col, byte_off, span_len, message }`, sorted by module and position and identical at `-O0` and `-O2`.
- **`.npkshd`** (`src/api_cli/npkshd_format.npk`): little-endian. `"NPKSHD01"` (8 bytes), `u32` format version, `u32` flags (bit 0: layout `std`; bit 1: push-constant cap `128`), `u64` `XXH64` of every byte after this field (its seed is the flags, so that a changed flag is noticed too), `u32` section count, then one `(u32 kind, u32 reserved, u64 offset, u64 length)` per section, then the section bytes, each section at the next multiple of 8. The kinds are: entry point (one section each), SPIR-V module (one each), the vertex stage of `@gui_fragment`, bindings, push constants, host module, CPU kernels; `npkshd_format.npk` gives each byte. There is one way to write a bundle: `load_npkshd` checks the checksum, that every section is where that way puts it, and that nothing follows the last, before it returns a view; it never traps on a malformed blob. `npkshader` is a leaf and does not import `npkcompress`, so `compiler_driver.npk` carries its own `XXH64` (about 60 lines; the empty input hashes to `0xEF46DB3751D8E999`). Applications that ship generated modules do not read `.npkshd` at run time; it is the tools' cache and interchange form.
- **`npkshaderc`**: `--target=spirv16,npk-spv,npk-refl,npk-cpu-simd,npkshd` (`msl` and `hlsl` answer `EShdTargetDeferred`), `--layout=scalar|std`, `--vulkan-version=1.4|1.3` (selects the push-constant cap, `256` or `128`), `-I DIR` (import roots; a module name that contains `/` or `\` or starts with `.` is refused, so an import cannot leave the roots), `--rt-import=PATH` (the path generated kernels use to import `q16_rt.npk`), `--deny=cpu-range`, `--max-total-trips=N`, `--check`, `--diagnostics=json|human`. Only the CLI performs I/O.

---

## 5. Parallel Zero-Collision Work-Package Breakdown (`34` WPs Across 6 Tracks)

After Phase 0 (`WP-SHD-01..03`), **6 parallel worker seats (`Track A..F`)** execute concurrently with zero overlapping writable files. `npkshader` is built before `npkvulkan`, so no `src/` module imports it. Three test programs do (`tests/test_safety_lavapipe.npk`, `tests/test_layout_lavapipe_roundtrip.npk`, `tests/test_gui_frag_vk_fb_parity.npk`): they cannot be compiled until `npkvulkan` exists, their `[[test]]` tables are added to `nitpick.toml` then, and the gates that need them (`AT-SHD-13`, `AT-SHD-18`, `AT-SHD-21`, and the execution halves of `AT-SHD-07`, `AT-SHD-09`, `AT-SHD-10`, `AT-SHD-16`) stay open until that point. Everything else is checkable at Tier 0, which is what the interpreter and the direct kernel calls are for; no test needs `npkrender-fb`. `WP-SHD-12`, `WP-SHD-13` and `WP-SHD-26` are deferred to Wave `F2` and block nothing:

| WP ID | Track | Exclusive Writable File Path(s) | Exact Deliverable & Technical Invariants | Depends On | Gate(s) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`WP-SHD-01`** | **Phase 0** | `nitpick.toml`, `src/contracts/ast_types.npk` | `ShaderStage` (`Vertex`, `Fragment`, `Compute`, `GuiFragment`), `LayoutMode`, `ShaderType` table, `ShaderLimits` (`max_fields=128`, `max_depth=64`, `max_ir_nodes=65536`, `max_source_bytes=1048576`, `max_call_depth=16`, `max_total_trips`), `ShaderDiag`, `ShaderSourceSet`, zero `DEF-235` banned words. | — | `AT-SHD-01` |
| **`WP-SHD-02`** | **Phase 0** | `src/contracts/shader_ir.npk` | Strictly sum-typed arena `NpkShaderIR` (`IrFunc`, structured `IrBlock`, SSA `IrInst`) + inter-pass `verify_ir_module` invariant checker (defeating `CVE-2026-14423` type-confusion class!). | `WP-SHD-01` | `AT-SHD-02` |
| **`WP-SHD-03`** | **Phase 0** | `scripts/build.sh`, `scripts/verify_seed.sh`, `src/seed/npkshader_seed.npk` | Out-of-tree `--extra-picky=no-wildx` builder + Phase-0 `-O0 == -O2` static ELF & NIKOS `SAFE` gate runner. | `WP-SHD-02` | `AT-SHD-03` |
| **`WP-SHD-04`** | **Track A** *(Frontend)* | `src/frontend/lexer_wgsl.npk` | Preprocessor-free UTF-8 `NpkSL`/WGSL tokenizer with line/col span tracking, typed integer/float suffixes (`i`, `u`, `f`), and attribute tokens (`@vertex`, `@fragment`, `@compute`, `@gui_fragment`, `@group`, `@binding`, `@push_constant`, `@max_trips`, `@range`, `@blend_src`). Float literals convert to the nearest `f32` by exact integer arithmetic (section 2.1). WGSL keywords and reserved words are refused as identifiers, so a source stays valid WGSL. Invalid UTF-8, a NUL byte, or a source above `ShaderLimits.max_source_bytes` (`1 MiB`) is an error at its offset. | `WP-SHD-01` | `AT-SHD-04` |
| **`WP-SHD-05`** | **Track A** *(Frontend)* | `src/frontend/parser_ast.npk` | Non-recursive depth-64 expression/statement/declaration parser for the subset of section 2.1 + WESL-style deterministic `@if(CONST_BOOL)` and DAG-checked `import` resolver that resolves against the caller's `ShaderSourceSet` only (zero cyclic imports, zero filesystem access). After an error the parser resynchronises at the next `;` or `}` and reports up to `64` diagnostics per module, so the IDE sees more than the first one. | `WP-SHD-04` | `AT-SHD-04`, `AT-SHD-05` |
| **`WP-SHD-06`** | **Track A** *(Frontend)* | `tests/test_frontend_parser.npk`, `tests/corpus/*.npksl` | Grammar conformance & diagnostic tests verifying rejection of implicit C promotions, `#define` directives, depth-65 nesting, `> 128`-field structs (`CVE-2026-40393`) and every construct section 2.1 excludes; correctly rounded float literals against `64` reference bit patterns. Also the corpus: `35` sources (`8` vertex, `12` fragment, `10` compute, and `5` `@gui_fragment` that exercise loops, integer arithmetic, hard edges and out-of-range intermediates), which with the `5` stdlib shaders are the 40 shaders the gates refer to. | `WP-SHD-05` | `AT-SHD-04`, `AT-SHD-05` |
| **`WP-SHD-07`** | **Track B** *(Sema & Safety)* | `src/sema_safety/typechecker.npk` | Strict zero-implicit-cast type checker, the closed built-in signature table of section 2.1, call-graph cycle (`EShdRecursion`) and depth check, `@gui_fragment` purity validator (no textures, atomics, barriers, storage writes, derivatives or `discard`; only built-ins that have a `Q16.16` implementation), and structured `AST -> NpkShaderIR` lowerer. | `WP-SHD-02`, `WP-SHD-05` | `AT-SHD-06` |
| **`WP-SHD-08`** | **Track B** *(Sema & Safety)* | `src/sema_safety/uniformity_loops.npk` | **Pass S2** (canonical-loop recogniser with exact trip counts, `@max_trips(N)` trip-break injector, and the `max_total_trips` check, together preventing GPU TDR `DEVICE_LOST`!) and **Pass S3** (W3C WGSL Uniformity CFG/DFG lattice rejecting `dpdx`/`dpdy`/`fwidth`/`textureSample`/barriers in divergent control flow!). | `WP-SHD-02` | `AT-SHD-07`, `AT-SHD-08` |
| **`WP-SHD-09`** | **Track B** *(Sema & Safety)* | `src/sema_safety/bounds_arith_sanitize.npk` | **Pass S1** (`clamp_shader_array_index` for fixed & runtime arrays with the empty-array skip, vector and matrix dynamic indices, `textureLoad` mip/coord clamping with explicit IR casts) and **Pass S4** (`sanitize_wgsl_sdiv_i32`/`udiv` guarding `b==0` & `INT32_MIN/-1`, `& 31u` shift-masking, clamped `f32 -> i32/u32` conversion, and the `@gui_fragment` domain pins). | `WP-SHD-02` | `AT-SHD-09`, `AT-SHD-10` |
| **`WP-SHD-10`** | **Track B** *(Sema & Safety)* | `src/sema_safety/layout_solver.npk` | Exact layout calculator (`place_vector_member`, `solve_module_layouts`) computing field offsets, array strides, matrix strides, explicit pad fields, struct sizes and Vulkan 1.4 (`256` B) / 1.3 (`128` B) push-constant budgets under the `scalar`, `std430` and `std140` rules of section 3, with `bool` members laid out as `u32`. The MSL and HLSL `cbuffer` rules are deferred with their back ends. | `WP-SHD-02` | `AT-SHD-11`, `AT-SHD-22` |
| **`WP-SHD-11`** | **Track C** *(SPIR-V 1.6)* | `src/backends/emit_spirv_1_6.npk` | Canonical SPIR-V 1.6 binary emitter following section 2.4: all `Function` `OpVariable`s in the entry block (the only place SPIR-V allows them), full `OpEntryPoint` interfaces, `LocalSizeId` (Vulkan 1.3/1.4), `OpSelectionMerge`/`OpLoopMerge`, `GLSL.std.450` intrinsics, `Block`/`Offset`/`ArrayStride`/`MatrixStride` decorations, the `@gui_fragment` wrapper and its vertex module, and the emitter self-check of section 2.6. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-12` |
| **`WP-SHD-12`** | **Track D** *(MSL & HLSL; deferred to Wave `F2`)* | `src/backends/emit_msl.npk` | Not part of the Linux first release. Metal 3.x MSL codegen: flattens `(group, binding)` + push constants into collision-free per-stage `[[buffer(N)]]` / `[[texture(N)]]` / `[[sampler(N)]]` slots (`MslSlotMap`), emits `packed_float3` + explicit pad fields (`wgpu#4522` fix), and optional `@vertex` NDC Y-flip. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-14` |
| **`WP-SHD-13`** | **Track D** *(MSL & HLSL; deferred to Wave `F2`)* | `src/backends/emit_hlsl_sm6.npk` | Not part of the Linux first release. Direct3D 12 HLSL SM 6.x codegen: maps `register(bN/tN/uN/sN, spaceG)`, `RootConstants`, 16B `cbuffer` straddle padding, `ByteAddressBuffer`/`StructuredBuffer` sanitized loads, and `@vertex` NDC Y-flip. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-15` |
| **`WP-SHD-14`** | **Track E** *(Reflection & CPU SIMD)* | `src/backends/emit_npk_reflection.npk` | Generates zero-wildx `*_refl.npk` Nitpick modules containing `#[derive(Copy)]` host uniform/push-constant/vertex structs built only from 4-byte fields (zero `DEF-235` keyword collisions: a member whose name is a Nitpick reserved word gets a fixed suffix), `assert_static(#size_of<T> == N)` per struct, member-offset and byte-size constants, descriptor layout descriptors, and for `@gui_fragment` the `<Name>ParamsQ16` struct with `<name>_params_to_q16`. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-16` |
| **`WP-SHD-15`** | **Track E** *(Reflection & CPU SIMD)* | `src/backends/emit_cpu_simd_fb.npk`, `src/backends/cpu_range.npk` | Compiles `@gui_fragment` `NpkShaderIR` into `--extra-picky=no-wildx` Nitpick `Q16.16` 4-pixel-wide `simd<int32, 4>` tile functions (`eval_<name>_tile_q16`, signature and rules of section 2.5): one lane value per vector component, mask-select control flow, every arithmetic step a call into `q16_rt` or a wrapping operator, premul `Bgra8Premul` output. Also the interval analysis that reports `WShdCpuRange`. | `WP-SHD-02`, `WP-SHD-10`, `WP-SHD-33` | `AT-SHD-17`, `AT-SHD-26` |
| **`WP-SHD-16`** | **Track F** *(Stdlib & Fuzzer)* | `src/api_cli/stdlib_ui/*.npksl`, `src/api_cli/stdlib_ui_sdf.npk`, `scripts/gen_stdlib_ui.py` | Built-in verified `@gui_fragment` UI shader suite for `npkgui` & `npkforge`: (1) OKLCH/HSV perceptual color-picker square & hue ring, (2) procedural dot/grid canvas background, (3) real-time frame-time/CPU sparkline fill (its `64` samples arrive in `params` as `array<vec4<f32>, 16>`, which is `flt32[64]` on the host: under the `std` layout an `array<f32, 64>` alone fills the `1,024` bytes `params` may have), (4) animated skeleton-loading shimmer, (5) circular progress/gauge SDF. Every edge is antialiased over one pixel from `1 / rect_px`, and all five compile under `--deny=cpu-range`, which makes them class A (section 2.5). | `WP-SHD-07`, `WP-SHD-15` | `AT-SHD-06`, `AT-SHD-18`, `AT-SHD-26` |
| **`WP-SHD-17`** | **Track F** *(Stdlib & Fuzzer)* | `tests/test_darthshader_ast_ir_fuzz.npk` | Dual AST grammar mutator + type-preserving `NpkShaderIR` fuzzer (`DarthShader` methodology, `50,000` generated shaders, fixed seed) asserting `0` crashes, `100%` `verify_ir_module` soundness, and that every emitted module passes the emitter self-check. Its generator also writes the `200` `@gui_fragment` shaders `AT-SHD-26` uses. | `WP-SHD-05`, `WP-SHD-07`, `WP-SHD-11` | `AT-SHD-23` |
| **`WP-SHD-18`** | **Integration** | `src/api_cli/compiler_driver.npk` | Orchestrates `Lexer -> Parser -> Typechecker -> constant folding (integers) -> Passes S1..S4 -> dead-code pruning -> LayoutSolver -> (constant folding for the target -> SPIR-V 1.6 + *_spv.npk + *_refl.npk + *_cpu_fb.npk)`, with `verify_ir_module` after every pass, and writes and loads `.npkshd` `XXH64`-verified bundles (format in section 4). | `WP-SHD-07..11`, `WP-SHD-14`, `WP-SHD-15`, `WP-SHD-24`, `WP-SHD-25` | `AT-SHD-19` |
| **`WP-SHD-19`** | **Integration** | `src/api_cli/npkshaderc_main.npk` | Standalone `npkshaderc` CLI executable with the options of section 4 (`--target`, `--layout`, `--vulkan-version=1.4\|1.3`, `-I`, `--rt-import`, `--deny=cpu-range`, `--max-total-trips`, `--check`, deterministic JSON/human diagnostics). The only module that performs I/O. | `WP-SHD-18` | `AT-SHD-19`, `AT-SHD-20` |
| **`WP-SHD-20`** | **Integration** | `tests/test_safety_passes_cve.npk`, `tests/test_safety_lavapipe.npk` | Safety & CVE suite in two programs. Compile-only, runs at Tier 0: non-uniform `dpdx`/`workgroupBarrier` fail compile, unbounded loops and over-budget nests fail compile, over-cap structs and push constants fail compile. Execution, needs `npkvulkan`: an OOB array access on Mesa `lavapipe` reads the clamped element (zero fault!), `x / 0` & `INT32_MIN / -1` return the WGSL values, and `@max_trips(64)` halts `while(true)` after 64 iterations without TDR! | `WP-SHD-18` | `AT-SHD-07..10`, `AT-SHD-13` |
| **`WP-SHD-21`** | **Integration** | `tests/test_layout_cross_api.npk`, `tests/test_layout_lavapipe_roundtrip.npk` | Tier 0 program: offsets, strides and sizes of `vec2`/`vec3`/`mat3x3`/`mat4x4`/array/nested structs under the three rules against tables written by hand from the specifications, and the generated `*_refl.npk` compiles with `npkc --extra-picky=no-wildx`. Execution program, needs `npkvulkan`: uploads populated structs to Mesa `lavapipe` compute shaders, reads back field values, and verifies **bit-exact** CPU<->GPU struct parity! | `WP-SHD-14`, `WP-SHD-18` | `AT-SHD-11`, `AT-SHD-16` |
| **`WP-SHD-22`** | **Integration** | `tests/test_gui_frag_vk_fb_parity.npk`, `scripts/run_cross_target_ci.sh` | Needs `npkvulkan`. Compiles the `10` `@gui_fragment` shaders of the corpus -> compiles the generated `*_cpu_fb.npk` with `npkc --extra-picky=no-wildx` -> renders the cases of `AT-SHD-18` on `npkvulkan` (`lavapipe` SPIR-V 1.6) and by calling the `Q16.16` `simd<int32,4>` kernels directly -> checks each shader against the thresholds of its class, and the two-frame switch of `AT-SHD-21`. | `WP-SHD-15`, `WP-SHD-16`, `WP-SHD-18` | `AT-SHD-13`, `AT-SHD-18`, `AT-SHD-21` |
| **`WP-SHD-23`** | **Polish & Proof** | `src/backends/spirv_disasm_debug.npk` | Human-readable SPIR-V 1.6 text disassembler & `OpLine` source-map annotator for `npkforge` shader hover inspection (zero external `spirv-dis` needed), and the debug information it reads (section 2.4). Two styles are what `spirv-dis` prints, letter for letter; a third shows the source lines between the instructions. It reads any words without a trap. Its text for each corpus module is one of the goldens of `AT-SHD-12` (`tests/golden/spirv_text`). | `WP-SHD-11` | `AT-SHD-12` |
| **`WP-SHD-24`** | **Polish & Proof** | `src/sema_safety/const_fold_q16.npk` | Deterministic compile-time constant folder. It runs in three modes. `Integers`, before Pass S1, on the module both back ends start from: an index or a loop bound such as `2 * N` is a constant to the passes. `Gpu`, on a copy for the SPIR-V emitter: `f32` expressions, and only the operations IEEE 754 rounds correctly (`+ - * /`, `sqrt`, `min`, `max`, `abs`, `floor`, `ceil`, `round`, `trunc`, conversions, comparisons), computed in integers because Nitpick has no cast between the bits of a `flt32` and an integer; a transcendental call on constants is left for the GPU, whose result no host can reproduce, and so is a NaN, an infinity or a subnormal number. `Cpu`, after all passes, for the kernel and the interpreter: every constant expression through `q16_rt`, so a folded value equals the value the kernel would compute; such a constant holds its `Q16.16` value (`IR_FLAG_Q16_CONST`), and the SPIR-V emitter refuses it. The range analysis runs before that. Integer operations are total, as Pass S4 makes them. | `WP-SHD-07`, `WP-SHD-33` | `AT-SHD-20`, `AT-SHD-25` |
| **`WP-SHD-25`** | **Polish & Proof** | `src/sema_safety/dead_binding_elim.npk` | Runs last. Removes functions no entry point reaches, instructions whose value nothing needs, variables that are written but never read, and blocks control never reaches; the module is built anew without them. Each `OpEntryPoint` interface lists only the variables that entry point uses, which the emitter sees to. It never removes a declared resource binding from the reflection data: the host's descriptor-set layout must not change because a shader stopped reading a binding. | `WP-SHD-07` | `AT-SHD-12` |
| **`WP-SHD-26`** | **Polish & Proof** *(deferred to Wave `F2`)* | `tests/test_msl_hlsl_golden_syntax.npk` | Not part of the Linux first release. Golden snapshot & structural grammar validator for emitted MSL 3.x and HLSL SM 6.x outputs (verifying `packed_float3` padding, `[[buffer(N)]]` uniqueness, and `cbuffer` 16B register packing). | `WP-SHD-12`, `WP-SHD-13` | `AT-SHD-14`, `AT-SHD-15` |
| **`WP-SHD-27`** | **Polish & Proof** | `tests/test_generated_npk_nikos.sh` | Runs `npkc --extra-picky=no-wildx` AND `SROA -> ikos-pp -> ikos-analyzer` on the **compiler-generated** `*_refl.npk`, `*_spv.npk` and `*_cpu_fb.npk` files of the corpus and on `q16_rt.npk`, and scans the generated kernels for trapping operators (`AT-SHD-24`). | `WP-SHD-19`, `WP-SHD-33` | `AT-SHD-17`, `AT-SHD-24` |
| **`WP-SHD-28`** | **Polish & Proof** | `tests/test_reproducible_aot_builds.npk` | Compiles the 40 shaders with `npkshaderc` built at `-O0` and at `-O2`, and with the source table in three different orders -> asserts 100% bit-for-bit identical `.npkshd`, `.spv`, `*_spv.npk`, `*_refl.npk`, and `*_cpu_fb.npk` outputs! | `WP-SHD-19` | `AT-SHD-20` |
| **`WP-SHD-29`** | **Polish & Proof** | `src/api_cli/ide_lsp_diagnostics.npk` | In-memory `check_npksl_diagnostics` entry point for live `UnderlineDeco::WavyDiagnostic` squiggles on `.npksl` files inside `npkforge` (Anvil): lex, parse, typecheck, the passes, the layout and the host names over the whole module, and no reuse between calls in the first release. It is the first phase of the compiler itself (`shader_analysis.npk`), after which nothing has a diagnostic of its own, so both give the same list; a target is written in it only where its size may exceed a limit. One mistake is one message: the uses of a name whose declaration is wrong are not reported. `diagnostic_range` gives the bytes to underline. | `WP-SHD-07..10` | `AT-SHD-04`, `AT-SHD-27` |
| **`WP-SHD-30`** | **Polish & Proof** | `tests/bench_compile_throughput.npk`, `roadmap/PERF-BASELINE.md` | Benchmarks compile speed, front-end re-check latency and kernel cost per pixel, and records the reference machine and the figures (`AT-SHD-27`). | `WP-SHD-19` | `AT-SHD-27` |
| **`WP-SHD-31`** | **Polish & Proof** | `roadmap/MILESTONES.md` | Complete 34-WP, 15-Port, 27-Gate signoff (the three deferred WPs and two deferred gates listed as such), CVE defense ledger, the recorded `spirv-val` run, and Lavapipe <-> SIMD parity report. | `WP-SHD-20..25`, `WP-SHD-27..30`, `WP-SHD-33`, `WP-SHD-34` | `AT-SHD-01..27` |
| **`WP-SHD-32`** | **Polish & Proof** | `README.md` | Complete `NpkSL` specification, `npkshaderc` CLI guide, host reflection workflow, and `@gui_fragment` failover tutorial; every fenced `npksl` block in it is compiled by the test of `AT-SHD-19`. | `WP-SHD-31` | `AT-SHD-19` |
| **`WP-SHD-33`** | **Track E** *(Reflection & CPU SIMD)* | `src/rt/q16_rt.npk`, `tests/test_q16_rt.npk`, `tests/golden/q16_rt_vectors.npk`, `scripts/gen_q16_vectors.py` | The `Q16.16` numeric runtime of section 2.5 (`PORT-SHD-14`): every operation in a scalar and a four-lane form that agree bit for bit, saturating, built only from wrapping lane operators, shifts, bitwise operators and `simd<int64, 4>` widening, with the lookup tables as module-level `fixed` arrays. The vectors are generated once with exact rational arithmetic and checked in. | `WP-SHD-01` | `AT-SHD-25` |
| **`WP-SHD-34`** | **Track E** *(Reflection & CPU SIMD)* | `src/backends/interp_q16.npk`, `tests/test_interp_kernel_bitexact.npk` | `interp_gui_fragment_tile_q16` (`PORT-SHD-15`): walks the `@gui_fragment` IR of a bundle pixel by pixel over the scalar `q16_rt`, with a value stack bounded by `ShaderLimits`. It is the preview path for hot reload (section 2.7) and the oracle the generated kernels are compared with. | `WP-SHD-02`, `WP-SHD-15`, `WP-SHD-19`, `WP-SHD-33` | `AT-SHD-26` |

---

## 6. Machine-Checkable Acceptance Gates (`AT-SHD-01..27`)

1. **`AT-SHD-01` (100% Pure Nitpick & Zero-C++ Toolchain)**: Entire `npkshader` library and `npkshaderc` CLI compile with `npkc --extra-picky=no-wildx` using `0` C/C++ files and `0` `DEF-235` banned identifiers.
2. **`AT-SHD-02` (Inter-Pass `IrVerifier` Soundness)**: `verify_ir_module` validates SSA dominance, structured merge blocks, and exact operand types after every pass (`0` untyped/dangling IR nodes). It also checks the arguments of every built-in, that control flow is structured as SPIR-V requires (which edges may leave a construct, one role per block, arms of a `switch` that meet at its end only), that fields an instruction does not have are empty, and that a value computed in a loop is used in that loop only.
3. **`AT-SHD-03` (NIKOS Formal Soundness `SAFE`)**: Bounds-clamping, WGSL division sanitization, multi-API layout solver, and uniformity gate functions pass `SROA -> ikos-pp -> ikos-analyzer` with `0` errors and `0` warnings (`SAFE`).
4. **`AT-SHD-04` (Zero-Preprocessor & Zero-Implicit-Cast Frontend)**: `#define`/`#include` and implicit `i32 <-> u32 <-> f32` conversions reject with exact `line:col` diagnostics; a source with three independent errors reports all three; and `check_npksl_diagnostics` returns the same list as the full compile for every corpus source and every negative test.
5. **`AT-SHD-05` (`CVE-2026-40393` Bounded AST & Struct Caps)**: Structs exceeding `128` members, ASTs deeper than `64` levels, cyclic `import`s, and recursive calls (`EShdRecursion`) fail cleanly with `0` stack recursion.
6. **`AT-SHD-06` (`@gui_fragment` Purity Enforcement)**: `@gui_fragment` shaders attempting texture sampling, storage writes, atomics, barriers, a derivative function, `discard`, or a built-in outside the `@gui_fragment` set fail typechecking at compile time, one negative test per construct; the five stdlib shaders pass.
7. **`AT-SHD-07` (GPU TDR Loop-Hang Immunity)**: Any `loop`/`while` without a canonical bound or `@max_trips(N)` fails compile, and so does a nest whose worst-case total exceeds `max_total_trips` (compile-only, Tier 0). With `npkvulkan`: a compute shader with an infinite loop annotated `@max_trips(64)` writes its trip counter to a storage buffer, and the value read back from Mesa `lavapipe` is `64`.
8. **`AT-SHD-08` (W3C WGSL Uniformity Enforcement)**: `dpdx`, `dpdy`, `fwidth`, `textureSample`, and `workgroupBarrier()` inside thread-divergent `if`/`switch`/`loop` blocks are 100% rejected.
9. **`AT-SHD-09` (Runtime Array & Texture OOB Clamping)**: With `npkvulkan`: a compute shader indexes fixed and runtime storage arrays and `textureLoad` coordinates with `-5` and `99999` taken from a uniform; reads return the value of the clamped element, writes land in the clamped element and leave sentinel values on both sides of the array unchanged, and an access to an empty runtime array reads zero. At Tier 0 the same indices are checked on the IR after pass S1 by the interpreter's integer evaluation.
10. **`AT-SHD-10` (Division-by-Zero, `INT32_MIN / -1`, Shift-Mask & Conversion Safety)**: With divisors, shift counts and floats read from a uniform so that nothing folds, `x / 0`, `x % 0`, `INT32_MIN / -1`, `x << 64u`, `i32(3.0e9)`, `u32(-1.0)` and `i32(NaN)` give the values of section 2.2 with `0` traps, identically in the `Q16.16` kernel (Tier 0) and on Mesa `lavapipe` (with `npkvulkan`).
11. **`AT-SHD-11` (Layout Exactness)**: `solve_module_layouts` matches hand-written offset, stride and size tables for the `scalar`, `std430` and `std140` rules across 100% of the test structs (`vec2`/`vec3`/`vec4`, `mat2x2`..`mat4x4`, arrays, nested structs, `bool` members, a trailing runtime array). The seed keeps checking the HLSL `cbuffer` rule of `place_vector_member`; the Metal and D3D12 parts of this gate are deferred with their back ends.
12. **`AT-SHD-12` (SPIR-V 1.6 Emission Checked Twice)**: At Tier 0, every module of the 40-shader corpus passes the emitter self-check of section 2.6, and its words and its disassembly text equal the checked-in goldens (a golden changes only in a commit that says why). Where `spirv-val` is installed the same modules pass `spirv-val --target-env vulkan1.3`; where it is not, the test prints a skip line. Once `npkvulkan` exists, every module also passes `npkvulkan::validate_spirv_module` (`PORT-VK-05`), with entry-block hoisted variables and `LocalSizeId`.
13. **`AT-SHD-13` (Live Mesa `lavapipe` Vulkan 1.4 Execution)**: Needs `npkvulkan` and a `lavapipe` ICD; a runner without them prints a skip line and the gate stays open. All 40 test vertex, fragment, `@gui_fragment`, and compute shaders compile into live Vulkan 1.4 PSOs and execute, with `0` messages from the Khronos validation layer where that layer is installed.
14. **`AT-SHD-14` (MSL 3.x Flattened Slot & `packed_float3` Correctness; deferred to Wave `F2`)**: Emitted `.metal` files contain zero cross-stage `[[buffer(N)]]` collisions and zero unpadded 16-byte `metal::float3` offset drifts.
15. **`AT-SHD-15` (HLSL SM 6.x Register & RootConstant Correctness; deferred to Wave `F2`)**: Emitted `.hlsl` files map `(group G, binding B)` cleanly to `spaceG` and respect 16-byte `cbuffer` row boundaries.
16. **`AT-SHD-16` (Bit-Exact `.npk` Host Reflection Round-Trip)**: Generated `*_refl.npk` structs compile under `npkc --extra-picky=no-wildx`, avoid every Nitpick reserved word (`DEF-235`), and pass their own `assert_static` size checks (Tier 0); with `npkvulkan`, every field round-trips bit-for-bit to and from GPU compute buffers under both bundle layouts.
17. **`AT-SHD-17` (Generated `*_cpu_fb.npk` Compiles `--extra-picky=no-wildx`)**: 100% of Nitpick SIMD CPU tile files emitted by `emit_cpu_simd_fb.npk` for the corpus compile cleanly under `npkc --extra-picky=no-wildx` with zero manual edits, and so does every generated `*_spv.npk`.
18. **`AT-SHD-18` (`@gui_fragment` Vulkan <-> CPU Kernel Visual Parity)**: Needs `npkvulkan`. Each of the 5 `stdlib_ui_sdf` shaders is rendered at `256 x 256` and at `97 x 41` (a width with a row tail), with three parameter sets listed in the test and `time_s` in `{0, 0.5, 1.015625}`, by `lavapipe` into a `B8G8R8A8_UNORM` image and by the kernel into a buffer. Every image pair meets the class A thresholds of section 2.5: every channel of every pixel within `3`, and `PSNR >= 46.0 dB`. The class B corpus shaders meet the class B rule, and the class C ones only have to complete.
19. **`AT-SHD-19` (`XXH64`-Protected `.npkshd` Bundle & CLI)**: `npkshaderc` writes bundles that `load_npkshd` reads back to the same sections; a bundle with any single bit flipped, a truncated bundle, and a bundle whose section table points outside the blob are each refused with an error and no trap; `--check` exits non-zero when one byte of a generated file is changed; and every fenced `npksl` block of `README.md` compiles.
20. **`AT-SHD-20` (100% Bit-Reproducible AOT Builds)**: `npkshaderc` built at `-O0` and `-O2` emits byte-for-byte identical outputs for every enabled target (`.spv`, `*_spv.npk`, `*_refl.npk`, `*_cpu_fb.npk`, `.npkshd`), whatever the order of the source table.
21. **`AT-SHD-21` (Custom-Shader GPU->CPU Switch)**: Needs `npkvulkan`. A headless test renders frame `n` of the OKLCH color picker through the SPIR-V pipeline on `lavapipe` and frame `n + 1` through `eval_<name>_tile_q16` with the same parameters; the two frames meet the thresholds of `AT-SHD-18`, and nothing is compiled or loaded between them. Killing `npkvk_drv` under a live widget is `AT-F1I-07` in `npkgui`, where the renderer and the toolkit exist.
22. **`AT-SHD-22` (Push-Constant `256` B / `128` B Cap Enforcement)**: Shaders exceeding `256` B push constants (or `128` B under `--vulkan-version=1.3`) fail at compile time with exact byte-overflow breakdown.
23. **`AT-SHD-23` (`50,000`-Shader `DarthShader` AST+IR Fuzz Gate)**: 50k mutated AST and IR programs (fixed seed) produce `0` compiler traps and `0` OOB accesses; every module the compiler does emit passes the emitter self-check, and passes `spirv-val` where it is installed. The generator's `@gui_fragment` shaders of whole numbers show a checksum of all their variables; `48` of them are checked in with their `lavapipe` images, which the CPU kernels reproduce bit for bit.
24. **`AT-SHD-24` (Generated Code Analysed by NIKOS and Free of Trapping Operators)**: Running `SROA -> ikos-pp -> ikos-analyzer` on the generated `*_refl.npk`, `*_spv.npk` and `*_cpu_fb.npk` modules of the corpus and on `q16_rt.npk` produces `0` errors and `0` warnings. NIKOS does not model Nitpick's own traps, so the script also scans each generated kernel and fails on a `+`, `-`, `*`, `/` or `%` applied to a lane value outside the wrapping operators and the `q16_rt` calls.
25. **`AT-SHD-25` (`Q16.16` Runtime Accuracy, Lane Equality and Trap Freedom)**: Every `q16_rt` function meets its bound of section 2.5 on the checked-in vectors (`4,096` per function, plus the range limits and zero); each `_x4` form equals its scalar form on every vector and on `1,000,000` pseudo-random `int32` inputs (fixed seed); a `2^20`-point sweep of the full `int32` range per function never reaches `failsafe`; and the constant folder gives the runtime's value for every constant expression in the corpus.
26. **`AT-SHD-26` (Interpreter == Generated Kernel, Bit for Bit)**: For the `10` `@gui_fragment` shaders of the corpus and `200` shaders from the fuzzer's generator (fixed seed, emitted into one module so that one `npkc` run builds them), `interp_gui_fragment_tile_q16` and `eval_<name>_tile_q16` write identical bytes for a `64 x 64` target and for a `13 x 7` tile at a non-zero `x0, y0`, at `-O0` and at `-O2`.
27. **`AT-SHD-27` (Throughput, Measured)**: At `-O2` on one core of the reference machine recorded in `roadmap/PERF-BASELINE.md` (CPU model, governor, compiler commit): the corpus concatenated to `10,000` lines compiles to SPIR-V + `*_refl.npk` + `*_cpu_fb.npk` at `>= 50,000` lines/s; `check_npksl_diagnostics` re-checks a `300`-line shader in `< 5 ms`; and the cost per pixel of each stdlib kernel on a `256 x 256` target is recorded. CI compares each figure with the one recorded for its own runner and fails on a slowdown above `1.5x`. The two absolute thresholds are the first author's targets with no measurement behind them: if the first run misses one, it is reset to the measured value times `1.25` and the file records the change.

---

## 7. Live-Verified Phase-0 Nitpick Seed (`npkc --extra-picky=no-wildx` + NIKOS `SAFE`)

Compiled and formally verified live on **2026-12-27**:
- **`npkc --extra-picky=no-wildx`** (`3f8b455` and `2ab8d2c`) -> static zero-libc `-O0` and `-O2` ELFs both exited with **`0`**.
- **NIKOS (`opt SROA` -> `ikos-pp -opt=basic` -> `ikos-analyzer -d=var-pack-dbm-congruence -a=boa -a=dbz -a=nullity -a=prover`)** -> **`227` checks: `47` ok, `180` unreachable, `0` errors, `0` warnings**. This covers the calls the harness makes with fixed arguments, not every input, and NIKOS does not model Nitpick traps such as `IntOverflow`; discharge `npkc --obligations` for those.

```nitpick
// Phase-0 Executable Seed & NIKOS Formal Soundness Harness for npkshader (shaglama/npkshader).
mod:npkshader_seed;

pub fixed int64:LAYOUT_SCALAR_VK14  = 1i64; // Vulkan 1.4 scalarBlockLayout (natural scalar alignment)
pub fixed int64:LAYOUT_STD430_WGSL  = 2i64; // WGSL / std430 (vec3 align = 16, size = 12!)
pub fixed int64:LAYOUT_HLSL_CBUFFER = 3i64; // D3D12 HLSL cbuffer (16B register rows; vectors never straddle 16B boundary!)

// 1. Tint/Naga-Style Runtime Array Bounds-Clamping Pass Helper (`clamp(idx, 0, len - 1)` on the signed index, so `-5` reads element 0; `len == 0` answers 0 and the caller must skip the access).
pub func:clamp_shader_array_index = uint32(int64:raw_idx, uint32:arr_len) pure never fails {
    if (arr_len == 0u32) { pass 0u32; }
    if (raw_idx <= 0i64) { pass 0u32; }
    uint32:max_idx = arr_len - 1u32;
    if (raw_idx >= (max_idx => int64)) { pass max_idx; }
    pass (raw_idx =>! uint32);
};

// 2. W3C WGSL Integer Division Sanitizer (prevents SPIR-V `OpSDiv` UB on `rhs == 0` AND signed overflow `INT32_MIN / -1`!).
// Per WGSL spec, runtime `lhs / 0` returns `lhs`, and `INT32_MIN / -1` wraps/returns `INT32_MIN` without trapping.
pub func:sanitize_wgsl_sdiv_i32 = int32(int32:lhs, int32:rhs) pure never fails {
    int64:l64 = lhs => int64;
    int64:r64 = rhs => int64;
    if (r64 == 0i64) { pass lhs; }
    int64:i32_min64 = (0i64 - 2147483647i64) - 1i64;
    if ((l64 == i32_min64) && (r64 == (0i64 - 1i64))) { pass lhs; }
    int64:quot = l64 / r64;
    pass (quot =>! int32);
};

// 3. Multi-API Host/Shader Struct Member Offset & Next-Cursor Calculator (`scalarBlockLayout` vs `WGSL/std430` vs `HLSL cbuffer`).
#[derive(Copy)]
pub struct:MemberPlacement = {
    int64:member_off;
    int64:next_off;
    int64:member_align;
};

pub func:place_vector_member = MemberPlacement(int64:curr_off, int64:lanes, int64:layout_mode) pure never fails {
    int64:off0 = is (curr_off < 0i64) : 0i64 : (is (curr_off > 65536i64) : 65536i64 : curr_off);
    int64:n = is (lanes < 1i64) : 1i64 : (is (lanes > 4i64) : 4i64 : lanes);
    int64:byte_sz = n * 4i64;

    if (layout_mode == 1i64) {
        // Vulkan 1.4 scalarBlockLayout: vec2/vec3/vec4 of f32/i32/u32 all align to 4 bytes!
        int64:rem4 = off0 % 4i64;
        int64:a4 = is (rem4 == 0i64) : off0 : (off0 + (4i64 - rem4));
        pass MemberPlacement{ member_off: a4, next_off: a4 + byte_sz, member_align: 4i64 };
    }
    if (layout_mode == 3i64) {
        // HLSL cbuffer: 4B base alignment, BUT if `[aligned_off, aligned_off + byte_sz)` crosses a 16-byte register boundary, bump to next 16B row!
        int64:rem_c4 = off0 % 4i64;
        int64:ac = is (rem_c4 == 0i64) : off0 : (off0 + (4i64 - rem_c4));
        int64:row_rem = ac % 16i64;
        int64:eff_off = is ((row_rem + byte_sz) > 16i64) : (ac + (16i64 - row_rem)) : ac;
        pass MemberPlacement{ member_off: eff_off, next_off: eff_off + byte_sz, member_align: 4i64 };
    }
    // Default WGSL / std430: scalar=4, vec2=8, vec3=16 (size 12!), vec4=16
    int64:al = is (n == 1i64) : 4i64 : (is (n == 2i64) : 8i64 : 16i64);
    int64:rem_w = off0 % al;
    int64:aw = is (rem_w == 0i64) : off0 : (off0 + (al - rem_w));
    pass MemberPlacement{ member_off: aw, next_off: aw + byte_sz, member_align: al };
};

// 4. W3C WGSL Uniformity & Loop-Bound TDR Guard Verifier.
pub func:verify_shader_safety_node = bool(bool:is_collective_op, bool:cf_is_uniform, int64:loop_max_trips, int64:struct_field_cnt) pure never fails {
    if (is_collective_op && (!cf_is_uniform)) { pass false; }
    if ((loop_max_trips < 0i64) || (loop_max_trips > 65536i64)) { pass false; }
    // Defeats CVE-2026-40393 unbounded struct field VLA stack corruption
    if ((struct_field_cnt < 0i64) || (struct_field_cnt > 128i64)) { pass false; }
    pass true;
};

pub func:nikos_proof_harness = int32() never fails {
    // 1. Array clamping: negative -> 0, OOB 99 on len 16 -> 15, len 0 -> 0
    if ((raw clamp_shader_array_index(0i64 - 5i64, 16u32)) != 0u32) { pass 1i32; }
    if ((raw clamp_shader_array_index(99i64, 16u32)) != 15u32) { pass 2i32; }
    if ((raw clamp_shader_array_index(3i64, 0u32)) != 0u32) { pass 3i32; }

    // 2. WGSL safe signed division: `42 / 0 -> 42`, `INT32_MIN / -1 -> INT32_MIN` without trap!
    if ((raw sanitize_wgsl_sdiv_i32(42i32, 0i32)) != 42i32) { pass 4i32; }
    int32:imin = (0i32 - 2147483647i32) - 1i32;
    if ((raw sanitize_wgsl_sdiv_i32(imin, 0i32 - 1i32)) != imin) { pass 5i32; }

    // 3. The classic `f32` (`curr_off = 4`) followed by `vec3<f32>` (`lanes = 3`) cross-API layout test:
    // - scalarBlockLayout (1): member_off = 4, next_off = 16
    // - WGSL/std430 (2):       member_off = 16 (16B align!), next_off = 28 (12B size!)
    // - HLSL cbuffer (3):      4 + 12 == 16 <= 16 -> fits in same 16B row at member_off = 4! Whereas at curr_off = 8, 8 + 12 = 20 > 16 -> bumps to 16!
    MemberPlacement:p_sc = raw place_vector_member(4i64, 3i64, 1i64);
    if ((p_sc.member_off != 4i64) || (p_sc.next_off != 16i64)) { pass 6i32; }
    MemberPlacement:p_wg = raw place_vector_member(4i64, 3i64, 2i64);
    if ((p_wg.member_off != 16i64) || (p_wg.next_off != 28i64)) { pass 7i32; }
    MemberPlacement:p_hl_fit = raw place_vector_member(4i64, 3i64, 3i64);
    MemberPlacement:p_hl_bump = raw place_vector_member(8i64, 3i64, 3i64);
    if ((p_hl_fit.member_off != 4i64) || (p_hl_bump.member_off != 16i64)) { pass 8i32; }

    // 4. Reject collective derivative/barrier op in non-uniform control flow
    if (raw verify_shader_safety_node(true, false, 64i64, 8i64)) { pass 9i32; }
    if (!(raw verify_shader_safety_node(true, true, 64i64, 8i64))) { pass 10i32; }

    pass 0i32;
};

func:main = int32(cstring[]:argv) {
    if (argv.len < 0i64) { exit 2i32; }
    exit (raw nikos_proof_harness());
};

// Exit codes: nitpick-libs/PLAYBOOK.md section 3 (DriverLeak = 103 is this stack's own; the PLAYBOOK assigns none).
func:failsafe = int32(Error:e) {
    pick (e) {
        (OutOfBounds)       { exit 94i32; },
        (IntOverflow)       { exit 93i32; },
        (DivByZero)         { exit 97i32; },
        (DivOverflow)       { exit 98i32; },
        (ShiftRange)        { exit 115i32; },
        (LimitViolated)     { exit 109i32; },
        (DecreasesViolated) { exit 108i32; },
        (HeapOom)           { exit 92i32; },
        (HeapBadRequest)    { exit 91i32; },
        (StackExhausted)    { exit 106i32; },
        (MachineFault)      { exit 107i32; },
        (Unreachable)       { exit 95i32; },
        (WildLeak)          { exit 96i32; },
        (DriverLeak)        { exit 103i32; },
        (*)                 { exit 99i32; }
    }
    exit 9i32;
};
```
