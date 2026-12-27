Model: Neon
Date: 2026-12-27
Project: `npkshader` (Pure-Nitpick AOT Shader Language, WGSL-Subset Frontend, Safety Sanitizer & Multi-Target SPIR-V 1.6 / MSL / HLSL / CPU-SIMD Compiler)
Target Repository: `https://github.com/shaglama/npkshader` (initial commit `d73e5f1fb6e25599b7ed6a45162ca75cbdd36c33`, `Apache-2.0`)
Wave: Nitpick GUI Ecosystem Wave `F1` (AOT GPU/CPU Shaders & Compile-Time Host Reflection)
Companion Repositories: `npkvulkan` (`8c9b515`), `npkrender-fb` (`c6fadab`), `npkrender-gui` (`c3dab1e`), `npkgui` (`80aed38`), future `npkmetal` & `npkd3d12`
Mandate: `safety > correctness > performance > all else` (`100% --extra-picky=no-wildx`, zero C++ `glslang`/`shaderc`/`DXC`/`Tint`, WGSL-compatible zero-preprocessor `NpkSL`, mandatory bounds-clamping + loop-TDR + WGSL uniformity + `OpSDiv` sanitizers, 5-target codegen including `.npk` reflection & `npkrender-fb` `Q16.16` `simd<int32,4>` CPU failover kernels, Z3/`npkprove` + NIKOS `SAFE`)

# `npkshader` Master Architecture & Parallel Implementation Blueprint

## 1. Executive Mandate & Five-Target AOT Architecture

**`shaglama/npkshader`** (`NPKShader -- Shader Library in Nitpick`, initial commit `d73e5f1fb6e25599b7ed6a45162ca75cbdd36c33`, `Apache-2.0`) is Nitpick's **100% pure, zero-C++, Ahead-of-Time (AOT) multi-target shader compiler, safety verifier, and host-reflection generator**.

Modern UI frameworks and GPU applications face a painful trilemma when authoring custom shaders:
- Linking C++ shader toolchains (`glslang`, `shaderc`, `SPIRV-Tools`, `DXC`, Chromium `Tint`) pulls `500,000+` lines of C++ into the build or runtime—exposing severe memory-corruption CVEs (`CVE-2026-40393` in Mesa NIR, `CVE-2026-14423` & `CVE-2026-14392` in Chrome `Tint`, `CVE-2025-6558` CISA KEV in `ANGLE`).
- Compiling shaders JIT at runtime causes multi-frame 16–80 ms pipeline-creation hitches (the exact failure mode that drove Flutter **`Impeller` / `impellerc`** to 100% build-time AOT compilation).
- Custom GPU widget shaders (`Makepad`-style procedural SDF gauges, color pickers, syntax highlights, waveform/plot surfaces) normally **break completely** when a GPU driver faults (`VK_ERROR_DEVICE_LOST`) and the application falls back to software rendering!

`npkshader` solves all three simultaneously by compiling a clean, preprocessor-free, deterministic **WGSL-compatible shader language (`NpkSL`)** through a formally verified intermediate representation (**`NpkShaderIR`**) into **five synchronized AOT outputs**:

1. **Validated SPIR-V 1.6 Binary (`npkvulkan::PORT-VK-05`)**: Targets Vulkan 1.4 (`scalarBlockLayout`, 256-B push constants) and Vulkan 1.3 (`std430`/`std140`, 128-B push constants), passing `npkvulkan`'s §2.4 11-section structural validator with zero C++ dependencies.
2. **Metal Shading Language — MSL (`npkmetal`, Wave `F2`)**: Emits Metal 3.x source with flattened cross-stage `[[buffer(N)]]` / `[[texture(N)]]` / `[[sampler(N)]]` binding tables and explicit `packed_float3` / pad fields defeating Metal's 16-byte `float3` alignment trap (`wgpu#4522`).
3. **HLSL Shader Model 6.x (`npkd3d12`, Wave `F2`)**: Emits Direct3D 12 HLSL (`register(bN/tN/uN/sN, spaceG)`, `RootConstants`, 16-byte `cbuffer` straddle-aware struct layouts, and optional clip-space Y-inversion).
4. **Compile-Time Nitpick Host Reflection Module (`*_refl.npk`)**: Emits `#[derive(Copy)]` Nitpick host structs with explicit `_pad` fields, exact byte sizes, descriptor-set schemas, and compile-time offset assertions—turning CPU<->GPU ABI mismatches into **compile-time `npkc` errors**!
5. **Deterministic Nitpick `Q16.16` `simd<int32, 4>` CPU Tile Kernel (`*_cpu_fb.npk` for `@gui_fragment`)**: For pure 2D procedural UI shaders (`@gui_fragment`), `npkshader` emits a zero-float, `--extra-picky=no-wildx` Nitpick SIMD tile function that plugs straight into **`npkrender-fb`**, guaranteeing that custom `npkgui` widget shaders **survive live `Vulkan -> Framebuffer` hot failover with near-pixel-identical visuals**!

---

## 2. `NpkSL` Language Contract, Four Mandatory Safety Passes & 2025–2026 CVE Defenses

### 2.1 Preprocessor-Free Deterministic `NpkSL` (WGSL Subset + `@gui_fragment`)

Drawing on **W3C WGSL (Oct 2026)** ([W3C WGSL](https://www.w3.org/TR/WGSL/)), **`WESL` (`@if` / module imports)**, **Chromium `Tint` per-backend IR dialects**, and **Khronos `Slang`**:
- **Zero C Preprocessor & Zero Implicit Conversions**: No `#define` macro bombs, no textual `#include` ambiguity, and **zero implicit numeric/boolean promotions** (`1 + 1.0` or `u32 + i32` is a type error—matching Nitpick's own zero-implicit-conversion philosophy!).
- **Entry-Point Stages**:
  - `@vertex`, `@fragment`, `@compute @workgroup_size(X, Y, Z)` (verifying `X * Y * Z <= 256` for portable Vulkan 1.4 / `128` for Vulkan 1.3 baseline).
  - **`@gui_fragment`**: Restricted pure 2D UI procedural shader stage receiving `(in_uv: vec2<f32>, rect_px: vec2<f32>, time_s: f32, params: UniformStruct) -> vec4<f32>` (premultiplied RGBA). Statically forbids `textureSample`, storage writes, atomics, barriers, and unbounded loops so it compiles cleanly to **both** GPU fragment shaders and `npkrender-fb` `Q16.16` `simd<int32, 4>` CPU tile kernels!

### 2.2 Four Mandatory IR Safety & Termination Passes (`src/sema_safety/*`)

Every `NpkShaderIR` module MUST pass all four safety transformations before reaching any backend emitter:

1. **Pass S1 — Automatic Array & Texture Bounds-Clamping (`Tint` / `Naga` Robustness Injection)**:
   - Because core Vulkan `robustBufferAccess` allows OOB writes to corrupt sibling fields within the same buffer and mobile drivers frequently misimplement `VK_KHR_robustness2` ([Vulkan Robustness Guide](https://docs.vulkan.org/guide/latest/robustness.html)), `npkshader` clamps every dynamic index directly in typed `NpkShaderIR`:
     - Fixed `array<T, N>`: `idx_safe = u32(clamp(idx, 0, N - 1))` for a signed index (a negative index reads element `0`), `min(idx, N - 1u)` for an unsigned one.
     - Runtime `array<T>`: `len = arrayLength(&buf); idx_safe = select(0u, min(u32(max(idx, 0)), len - 1u), len > 0u)` (`clamp_shader_array_index`, proven `SAFE` in Section 7!).
     - `textureLoad(tex, coord, level)`: clamps `level` to `[0, textureNumLevels(tex) - 1]` and `coord` to `[0, textureDimensions(tex, level_safe) - 1]` using explicit IR type casts (avoiding `naga` `#10037`'s backend overload mismatch!).
2. **Pass S2 — Static Loop-Bound & GPU TDR Watchdog Guard**:
   - Infinite shader loops hang the GPU until the OS triggers a Timeout Detection and Recovery (TDR) reset (`VK_ERROR_DEVICE_LOST`), disrupting every GPU window on the desktop.
   - `NpkSL` requires every loop to carry either a statically provable constant range (`for (var i: u32 = 0u; i < 16u; i += 1u)`) or an explicit `@max_trips(N)` annotation (`N <= 65,536` for `@compute`, `N <= 256` for `@gui_fragment`), lowered with a monotonic hardware trip counter `if (_npk_trip >= N) { break; }`!
3. **Pass S3 — W3C WGSL Uniformity Graph Verifier**:
   - Builds the static control-flow + data-flow uniformity lattice (`Uniform` < `NonUniform`). Non-uniform sources are every entry-point `@builtin` input except `workgroup_id` and `num_workgroups` (and, with subgroups in a compute stage, `subgroup_size` and `num_subgroups`), every user `@location` input, and loads from read-write storage, `workgroup`, or read-write storage textures.
   - Rejects at compile time any collective or quad-derivative op (`dpdx`, `dpdy`, `fwidth`, implicit-LOD `textureSample`, `workgroupBarrier`, `storageBarrier`) reachable under `NonUniform` control flow (`verify_shader_safety_node`).
4. **Pass S4 — Division-by-Zero, `INT32_MIN / -1` & Shift-Width Sanitizer**:
   - SPIR-V `OpSDiv` / `OpUDiv` / `OpShiftLeftLogical` exhibit undefined behavior on zero divisors, `-2147483648 / -1`, or shift counts `>= 32`, and HLSL `FXC`/`DXC` rejects provable dynamic zero divisions (`X4010`).
   - `npkshader` lowers integer `/` and `%` through `sanitize_wgsl_sdiv_i32` / `udiv` (`a / 0 -> a`, `INT32_MIN / -1 -> INT32_MIN`, `a % 0 -> 0`, `INT32_MIN % -1 -> 0`) and masks all shift RHS operands with `& 31u`!

### 2.3 Six Real 2025–2026 Shader-Compiler CVEs and How `npkshader` Avoids or Contains Them

| CVE / Incident | Affected Compiler | Root Cause | `npkshader` Answer |
| :--- | :--- | :--- | :--- |
| **`CVE-2026-40393`** *(Apr 2026, CVSS 8.1)* | **Mesa `NIR`** (`< 25.3.6` / `< 26.0.1`) | Attacker-controlled shader struct field count passed to `NIR_VLA` (`alloca`) -> stack OOB write ([ZeroPath](https://zeropath.com/blog/cve-2026-40393-mesa-webgpu-out-of-bounds-write)). | Zero `alloca`/VLAs (`100% --extra-picky=no-wildx`), `max_struct_fields <= 128`, `max_ast_depth <= 64`, `max_ir_nodes <= 65,536`. |
| **`CVE-2026-14423`** *(Jul 2026, CVSS 9.6)* | **Chrome `Tint`** (`< 150.0.7871.46`) | Type confusion (`CWE-843`) reachable from a crafted page -> sandbox escape ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-14423)). | Sum-typed Nitpick `enum:IrInst` (`pick` exhaustive matching, zero `reinterpret_cast` or C++ RTTI pointer downcasts) + inter-pass `verify_ir_types`. |
| **`CVE-2026-14392`** & **`CVE-2026-79239`** *(Jul–Aug 2026)* | **Chrome `Tint`** | OOB write (`14392`, CVSS 9.6) and, on Android, OOB read (`79239`, Low severity) in the runtime shader compiler ([SentinelOne](https://www.sentinelone.com/vulnerability-database/cve-2026-14392/)). | Bounds-checked Nitpick slices + **strictly AOT build-time execution** (zero runtime shader compiler inside `npkvk_drv` or `npkgui`!). |
| **`CVE-2025-6558`** *(Jul 2025, **CISA KEV**)* | **Chrome `ANGLE`** | Insufficient frontend validation forwarding hostile constructs to backend driver translator ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2025-6558)). | Strict 4-pass frontend sanitizer + `npkvulkan::validate_spirv_module` double-gate before SPIR-V ever touches a vendor ICD. |
| **`CVE-2026-9034`** *(Sep 2026, CVSS 7.8)* | **Arm Mali** Bifrost / Valhall / 5th Gen userspace driver (`r42p0–r55p0`) | Use-After-Free reachable through valid GPU processing, WebGL and WebGPU included; fixed in `r56p0` ([NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-9034)). | No shader form avoids it, since valid work reaches it. The userspace driver runs inside the supervised `npkvk_drv` child (`D-149`), so a hit costs that process, and `npkrender-gui` fails over to `npkrender-fb`; the driver update is the fix. |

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

---

## 4. Repository Layout & Frozen 13-Port Contract (`PORT-SHD-01..13`)

Aligning directly with `research/`, `roadmap/`, and `src/` in `shaglama/npkshader` (`d73e5f1`):

```
npkshader/
├── LICENSE                                  # Existing Apache-2.0 (commit d73e5f1)
├── README.md                                # NpkSL language reference, 5-target AOT pipeline & @gui_fragment SIMD guide
├── nitpick.toml                             # 100% pure Nitpick (--extra-picky=no-wildx); shares SPIR-V contract with npkvulkan
├── research/
│   └── NPKSHADER-MASTER-BLUEPRINT.md        # This master blueprint
├── roadmap/
│   └── MILESTONES.md                        # Track A..F parallel execution checklist & CVE/DarthShader fuzz log
├── scripts/
│   ├── build.sh                             # npkc --extra-picky=no-wildx static builder (lib + npkshaderc CLI)
│   ├── verify_seed.sh                       # Phase-0 seed -O0/-O2 parity + NIKOS SAFE gate
│   └── run_cross_target_ci.sh               # Compiles 40 shaders -> SPIR-V (lavapipe) + CPU SIMD + MSL/HLSL golden diff
├── src/
│   ├── contracts/
│   │   ├── ast_types.npk                    # PORT-SHD-01: ShaderStage (Vertex, Fragment, Compute, GuiFragment), ScalarKind, ShaderTypeId, BindingSlot, ShaderLimits, EShd*
│   │   └── shader_ir.npk                    # PORT-SHD-02: Arena-indexed NpkShaderIR, IrFunc, IrBlock (Structured If/Switch/BoundedLoop), IrInst, IrVerifier
│   ├── frontend/
│   │   ├── lexer_wgsl.npk                   # PORT-SHD-03: Zero-preprocessor UTF-8 NpkSL/WGSL lexer (exact span diagnostics, numeric suffixes i/u/f, attributes @group/@binding/@max_trips)
│   │   └── parser_ast.npk                   # PORT-SHD-03: Non-recursive bounded-depth (<= 64) parser & WESL-style static `@if(FEATURE)` / `import` module resolver
│   ├── sema_safety/
│   │   ├── typechecker.npk                  # PORT-SHD-04: Zero-implicit-conversion type checker, `@gui_fragment` purity gate, & AST -> NpkShaderIR lowerer
│   │   ├── uniformity_loops.npk             # PORT-SHD-04: Pass S2 (static trip-count & TDR loop guard) + Pass S3 (W3C WGSL Uniformity lattice verifier)
│   │   ├── bounds_arith_sanitize.npk        # PORT-SHD-04: Pass S1 (clamp_shader_array_index & textureLoad clamp) + Pass S4 (sanitize_wgsl_sdiv_i32 & shift & 31u)
│   │   ├── const_fold_q16.npk               # WP-SHD-24: Deterministic constant folder shared by the float32 and Q16.16 targets
│   │   ├── dead_binding_elim.npk            # WP-SHD-25: Unused descriptor-binding & helper-function eliminator
│   │   └── layout_solver.npk                # PORT-SHD-05: Multi-API struct/array layout engine (scalarBlockLayout, std430, std140, HLSL cbuffer, MSL packed_float3, <=256B push_constant check)
│   ├── backends/
│   │   ├── emit_spirv_1_6.npk               # PORT-SHD-06: NpkShaderIR -> canonical SPIR-V 1.6 emitter + built-in SPIR-V §2.4 structural self-audit (wires straight into npkvulkan::PORT-VK-05)
│   │   ├── emit_msl.npk                     # PORT-SHD-07: NpkShaderIR -> Metal 3.x MSL emitter (cross-stage flattened [[buffer/texture/sampler(N)]] map, packed_float3 padding, NDC Y-flip option)
│   │   ├── emit_hlsl_sm6.npk                # PORT-SHD-08: NpkShaderIR -> Direct3D 12 HLSL SM 6.x emitter (register(b/t/u/s, spaceG), RootConstants, cbuffer padding, NDC Y-flip option)
│   │   ├── emit_npk_reflection.npk          # PORT-SHD-09: Emits `*_refl.npk` Nitpick host structs (#[derive(Copy)], explicit _pad bytes, offset static asserts, descriptor table metadata)
│   │   ├── spirv_disasm_debug.npk           # WP-SHD-23: SPIR-V 1.6 text disassembler & OpLine source-map annotator
│   │   └── emit_cpu_simd_fb.npk             # PORT-SHD-10: Compiles `@gui_fragment` NpkShaderIR -> zero-float `Q16.16` `simd<int32,4>` `.npk` tile kernel for `npkrender-fb` failover!
│   └── api_cli/
│       ├── compiler_driver.npk              # PORT-SHD-11: Programmatic AOT `compile_shader_bundle` API + `.npkshd` multi-target binary package writer (`XXH64` verified)
│       ├── stdlib_ui_sdf.npk                # PORT-SHD-12: Standard library of verified `@gui_fragment` modules (OKLCH color picker, HSV wheel, audio/CPU sparkline, CRT/grid canvas, shimmer)
│       ├── ide_lsp_diagnostics.npk          # WP-SHD-29: Incremental in-memory check_npksl_diagnostics for nitpick-ide
│       └── npkshaderc_main.npk              # PORT-SHD-13: Turnkey `npkshaderc` CLI tool integrated with `npkmake` & `nitpick-ide` build tasks
└── tests/
    ├── test_frontend_parser.npk             # Grammar conformance, implicit-promotion / #define / depth-65 / >128-field rejection
    ├── test_safety_passes_cve.npk           # CVE-2026-40393 (>128 fields), CVE-2026-14423, OOB dynamic array clamp, INT32_MIN/-1 div, non-uniform dpdx/barrier rejection, infinite loop TDR guard
    ├── test_layout_cross_api.npk            # Exhaustive vec2/vec3/mat3x3/array/nested-struct offset parity across scalarBlockLayout, std430, std140, MSL, HLSL & generated *_refl.npk
    ├── test_gui_frag_vk_fb_parity.npk       # Compiles `@gui_fragment` shaders -> runs SPIR-V 1.6 on Mesa Lavapipe AND generated Q16.16 SIMD `.npk` on npkrender-fb -> asserts PSNR >= 46 dB!
    ├── test_msl_hlsl_golden_syntax.npk      # Golden snapshots & structural checks of emitted MSL 3.x and HLSL SM 6.x
    ├── test_generated_npk_nikos.sh          # no-wildx + NIKOS gate over the generated *_refl.npk and *_cpu_fb.npk
    ├── test_reproducible_aot_builds.npk     # Bit-identical outputs of 40 shaders across -O0/-O2 and shuffled hash seeds
    ├── bench_compile_throughput.npk         # AOT lines/sec & ms-per-UI-shader benchmark
    └── test_darthshader_ast_ir_fuzz.npk     # Dual grammar-mutating AST + type-preserving IR fuzzer (DarthShader methodology, 50,000 cases, 0 panics, 100% IrVerifier pass)
```

| Port ID | Module Path | Exported Contracts | Consumers |
| :--- | :--- | :--- | :--- |
| **`PORT-SHD-01`** | `src/contracts/ast_types.npk` | `ShaderStage`, `ScalarKind`, `ShaderType`, `BindingSlot`, `LayoutMode`, `ShaderLimits`, `EShd*` | All `npkshader` tracks |
| **`PORT-SHD-02`** | `src/contracts/shader_ir.npk` | `NpkShaderIR`, `IrFunc`, `IrBlock`, `IrInst`, `verify_ir_module` | `PORT-SHD-04..11` |
| **`PORT-SHD-03`** | `src/frontend/lexer_wgsl.npk`, `src/frontend/parser_ast.npk` | `tokenize_npksl`, `parse_npksl_module`, `resolve_static_if_imports` | `PORT-SHD-04`, `nitpick-ide` syntax diagnostics |
| **`PORT-SHD-04`** | `src/sema_safety/typechecker.npk`, `src/sema_safety/uniformity_loops.npk`, `src/sema_safety/bounds_arith_sanitize.npk` | `lower_and_typecheck`, `verify_uniformity_and_loops`, `inject_bounds_and_div_sanitizers` | `PORT-SHD-11` |
| **`PORT-SHD-05`** | `src/sema_safety/layout_solver.npk` | `StructLayoutPlan`, `place_vector_member`, `solve_module_layouts` | `PORT-SHD-06..10` |
| **`PORT-SHD-06`** | `src/backends/emit_spirv_1_6.npk` | `emit_spirv_1_6_words` (validated SPIR-V 1.6 `uint32[]`) | `npkvulkan` (`PORT-VK-05,09`), `PORT-SHD-11` |
| **`PORT-SHD-07`** | `src/backends/emit_msl.npk` | `emit_metal_msl_source` + `MslSlotMap` | Future `npkmetal`, `PORT-SHD-11` |
| **`PORT-SHD-08`** | `src/backends/emit_hlsl_sm6.npk` | `emit_d3d12_hlsl_source` + `HlslRootSigDesc` | Future `npkd3d12`, `PORT-SHD-11` |
| **`PORT-SHD-09`** | `src/backends/emit_npk_reflection.npk` | `emit_nitpick_reflection_npk` (`*_refl.npk` host bindings) | `npkrender-gui`, `npkgui`, user apps |
| **`PORT-SHD-10`** | `src/backends/emit_cpu_simd_fb.npk` | `emit_nitpick_cpu_simd_tile_npk` (`*_cpu_fb.npk` `Q16.16` `simd<int32,4>` kernel) | `npkrender-fb`, `npkrender-gui` failover |
| **`PORT-SHD-11`** | `src/api_cli/compiler_driver.npk` | `CompiledShaderBundle`, `compile_npksl_to_bundle` | `PORT-SHD-12`, `PORT-SHD-13` |
| **`PORT-SHD-12`** | `src/api_cli/stdlib_ui_sdf.npk` | Pre-verified `@gui_fragment` UI widget shader library | `npkgui` custom controls & `nitpick-ide` |
| **`PORT-SHD-13`** | `src/api_cli/npkshaderc_main.npk` | `npkshaderc` AOT command-line compiler | `npkmake` build system & CI |

---

## 5. Parallel Zero-Collision Work-Package Breakdown (`32` WPs Across 6 Tracks)

After Phase 0 (`WP-SHD-01..03`), **6 parallel worker seats (`Track A..F`)** execute concurrently with zero overlapping writable files. `npkshader` is built before `npkvulkan` and `npkrender-fb`, so no `src/` module imports them; only the test programs of `WP-SHD-20..22` do, and those three WPs wait until both repositories can render:

| WP ID | Track | Exclusive Writable File Path(s) | Exact Deliverable & Technical Invariants | Depends On | Gate(s) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`WP-SHD-01`** | **Phase 0** | `nitpick.toml`, `src/contracts/ast_types.npk` | `ShaderStage` (`Vertex`, `Fragment`, `Compute`, `GuiFragment`), `LayoutMode`, `ShaderType` table, `ShaderLimits` (`max_fields=128`, `max_depth=64`, `max_ir_nodes=65536`), zero `DEF-235` banned words. | — | `AT-SHD-01` |
| **`WP-SHD-02`** | **Phase 0** | `src/contracts/shader_ir.npk` | Strictly sum-typed arena `NpkShaderIR` (`IrFunc`, structured `IrBlock`, SSA `IrInst`) + inter-pass `verify_ir_module` invariant checker (defeating `CVE-2026-14423` type-confusion class!). | `WP-SHD-01` | `AT-SHD-02` |
| **`WP-SHD-03`** | **Phase 0** | `scripts/build.sh`, `scripts/verify_seed.sh` | Out-of-tree `--extra-picky=no-wildx` builder + Phase-0 `-O0 == -O2` static ELF & NIKOS `SAFE` gate runner. | `WP-SHD-02` | `AT-SHD-03` |
| **`WP-SHD-04`** | **Track A** *(Frontend)* | `src/frontend/lexer_wgsl.npk` | Preprocessor-free UTF-8 `NpkSL`/WGSL tokenizer with line/col span tracking, typed integer/float suffixes (`i`, `u`, `f`), and attribute tokens (`@vertex`, `@fragment`, `@compute`, `@gui_fragment`, `@group`, `@binding`, `@push_constant`, `@max_trips`). | `WP-SHD-01` | `AT-SHD-04` |
| **`WP-SHD-05`** | **Track A** *(Frontend)* | `src/frontend/parser_ast.npk` | Non-recursive depth-64 expression/statement/declaration parser + WESL-style deterministic `@if(CONST_BOOL)` and DAG-checked `import` resolver (zero cyclic imports, zero filesystem escapes). | `WP-SHD-04` | `AT-SHD-04`, `AT-SHD-05` |
| **`WP-SHD-06`** | **Track A** *(Frontend)* | `tests/test_frontend_parser.npk` | Grammar conformance & diagnostic tests verifying rejection of implicit C promotions, `#define` directives, depth-65 nesting, and `> 128`-field structs (`CVE-2026-40393`). | `WP-SHD-05` | `AT-SHD-04`, `AT-SHD-05` |
| **`WP-SHD-07`** | **Track B** *(Sema & Safety)* | `src/sema_safety/typechecker.npk` | Strict zero-implicit-cast type checker, built-in math/vector/matrix/texture signature table, `@gui_fragment` purity validator (no textures/atomics/barriers/storage writes), and structured `AST -> NpkShaderIR` lowerer. | `WP-SHD-02`, `WP-SHD-05` | `AT-SHD-06` |
| **`WP-SHD-08`** | **Track B** *(Sema & Safety)* | `src/sema_safety/uniformity_loops.npk` | **Pass S2** (static constant loop bound prover + `@max_trips(N)` hardware trip-break injector preventing GPU TDR `DEVICE_LOST`!) and **Pass S3** (W3C WGSL Uniformity CFG/DFG lattice rejecting `dpdx`/`dpdy`/`fwidth`/`textureSample`/barriers in divergent control flow!). | `WP-SHD-02` | `AT-SHD-07`, `AT-SHD-08` |
| **`WP-SHD-09`** | **Track B** *(Sema & Safety)* | `src/sema_safety/bounds_arith_sanitize.npk` | **Pass S1** (`clamp_shader_array_index` for fixed & runtime arrays + `textureLoad` mip/coord clamping with explicit IR casts) and **Pass S4** (`sanitize_wgsl_sdiv_i32`/`udiv` guarding `b==0` & `INT32_MIN/-1` + `& 31u` shift-masking). | `WP-SHD-02` | `AT-SHD-09`, `AT-SHD-10` |
| **`WP-SHD-10`** | **Track B** *(Sema & Safety)* | `src/sema_safety/layout_solver.npk` | Exact multi-target layout calculator (`place_vector_member`) computing field offsets, array strides, matrix strides, explicit pad fields, and Vulkan 1.4 (`256` B) / 1.3 (`128` B) push-constant budgets across `scalarBlockLayout`, `std430`, `std140`, MSL, and HLSL `cbuffer`. | `WP-SHD-02` | `AT-SHD-11` |
| **`WP-SHD-11`** | **Track C** *(SPIR-V 1.6)* | `src/backends/emit_spirv_1_6.npk` | Canonical SPIR-V 1.6 binary emitter: hoists all `Function` `OpVariable`s to entry block (the only place SPIR-V allows them), emits `LocalSizeId` (Vulkan 1.3/1.4), `OpSelectionMerge`/`OpLoopMerge`, `GLSL.std.450` intrinsics, `Offset`/`Block` decorations, and self-validates via SPIR-V §2.4 11-section rules! | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-12`, `AT-SHD-13` |
| **`WP-SHD-12`** | **Track D** *(MSL & HLSL)* | `src/backends/emit_msl.npk` | Metal 3.x MSL codegen: flattens `(group, binding)` + push constants into collision-free per-stage `[[buffer(N)]]` / `[[texture(N)]]` / `[[sampler(N)]]` slots (`MslSlotMap`), emits `packed_float3` + explicit pad fields (`wgpu#4522` fix), and optional `@vertex` NDC Y-flip. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-14` |
| **`WP-SHD-13`** | **Track D** *(MSL & HLSL)* | `src/backends/emit_hlsl_sm6.npk` | Direct3D 12 HLSL SM 6.x codegen: maps `register(bN/tN/uN/sN, spaceG)`, `RootConstants`, 16B `cbuffer` straddle padding, `ByteAddressBuffer`/`StructuredBuffer` sanitized loads, and `@vertex` NDC Y-flip. | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-15` |
| **`WP-SHD-14`** | **Track E** *(Reflection & CPU SIMD)* | `src/backends/emit_npk_reflection.npk` | Generates zero-wildx `*_refl.npk` Nitpick modules containing `#[derive(Copy)]` host uniform/push-constant/vertex structs (zero `DEF-235` keyword collisions!), byte-size constants, descriptor layout descriptors, and pure `verify_abi_offsets()` self-tests! | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-16` |
| **`WP-SHD-15`** | **Track E** *(Reflection & CPU SIMD)* | `src/backends/emit_cpu_simd_fb.npk` | Compiles `@gui_fragment` `NpkShaderIR` directly into `--extra-picky=no-wildx` Nitpick `Q16.16` 4-pixel-wide `simd<int32, 4>` tile functions (`eval_<name>_tile_q16`, including deterministic `Q16.16` `smoothstep`, `mix`, `length`/`isqrt`, `sin`/`cos` LUT, and premul `Bgra8Premul` output for `npkrender-fb`!). | `WP-SHD-02`, `WP-SHD-10` | `AT-SHD-17`, `AT-SHD-18` |
| **`WP-SHD-16`** | **Track F** *(Stdlib & Fuzzer)* | `src/api_cli/stdlib_ui_sdf.npk` | Built-in verified `@gui_fragment` UI shader suite for `npkgui` & `nitpick-ide`: (1) OKLCH/HSV perceptual color-picker square & hue ring, (2) procedural dot/grid canvas background, (3) real-time frame-time/CPU sparkline fill, (4) animated skeleton-loading shimmer, (5) circular progress/gauge SDF. | `WP-SHD-01` | `AT-SHD-18`, `AT-SHD-21` |
| **`WP-SHD-17`** | **Track F** *(Stdlib & Fuzzer)* | `tests/test_darthshader_ast_ir_fuzz.npk` | Dual AST grammar mutator + type-preserving `NpkShaderIR` fuzzer (`DarthShader` methodology, `50,000` generated shaders) asserting `0` crashes, `100%` `verify_ir_module` soundness, and `100%` valid SPIR-V 1.6 word bounds. | `WP-SHD-05`, `WP-SHD-07`, `WP-SHD-11` | `AT-SHD-23` |
| **`WP-SHD-18`** | **Integration** | `src/api_cli/compiler_driver.npk` | Orchestrates `Lexer -> Parser -> Typechecker -> Passes S1..S4 -> LayoutSolver -> (SPIR-V 1.6 + MSL + HLSL + *_refl.npk + *_cpu_fb.npk)` and packages `.npkshd` `XXH64`-verified AOT bundles. | `WP-SHD-07..15` | `AT-SHD-19` |
| **`WP-SHD-19`** | **Integration** | `src/api_cli/npkshaderc_main.npk` | Standalone `npkshaderc` CLI executable (`--target=spirv16,msl,hlsl,npk-refl,npk-cpu-simd`, `--vulkan-version=1.4\|1.3`, `--max-gui-trips=256`, deterministic JSON/human diagnostics). | `WP-SHD-18` | `AT-SHD-19`, `AT-SHD-20` |
| **`WP-SHD-20`** | **Integration** | `tests/test_safety_passes_cve.npk` | End-to-end safety & CVE suite: proves OOB array access on Mesa `lavapipe` reads clamped element (zero fault!), `x / 0` & `INT32_MIN / -1` return deterministic values, non-uniform `dpdx`/`workgroupBarrier` fail compile, and `@max_trips(64)` halts `while(true)` in 64 iterations without TDR! | `WP-SHD-18` | `AT-SHD-07..10`, `AT-SHD-22` |
| **`WP-SHD-21`** | **Integration** | `tests/test_layout_cross_api.npk` | Compiles generated `*_refl.npk` with `npkc --extra-picky=no-wildx`, uploads populated `vec2`/`vec3`/`mat4x4`/array structs to Mesa `lavapipe` compute shaders, reads back field values, and verifies **bit-exact** CPU<->GPU struct parity! | `WP-SHD-14`, `WP-SHD-18` | `AT-SHD-11`, `AT-SHD-16` |
| **`WP-SHD-22`** | **Integration** | `tests/test_gui_frag_vk_fb_parity.npk`, `scripts/run_cross_target_ci.sh` | Compiles all 5 `stdlib_ui_sdf.npk` `@gui_fragment` shaders -> compiles generated `*_cpu_fb.npk` with `npkc --extra-picky=no-wildx` -> renders `256 x 256` tiles on both `npkvulkan` (`lavapipe` SPIR-V 1.6) and `npkrender-fb` (`Q16.16` `simd<int32,4>`) -> proves `PSNR >= 46.0 dB` cross-backend parity! | `WP-SHD-15`, `WP-SHD-16`, `WP-SHD-18` | `AT-SHD-17`, `AT-SHD-18`, `AT-SHD-21` |
| **`WP-SHD-23`** | **Polish & Proof** | `src/backends/spirv_disasm_debug.npk` | Human-readable SPIR-V 1.6 text disassembler & `OpLine` source-map annotator for `nitpick-ide` shader hover inspection (zero external `spirv-dis` needed). | `WP-SHD-11` | `AT-SHD-13` |
| **`WP-SHD-24`** | **Polish & Proof** | `src/sema_safety/const_fold_q16.npk` | Deterministic compile-time constant folder evaluating pure math expressions (`pi`, matrix multiplies, color-space constants) identically across GPU float32 and CPU `Q16.16` targets. | `WP-SHD-07` | `AT-SHD-20` |
| **`WP-SHD-25`** | **Polish & Proof** | `src/sema_safety/dead_binding_elim.npk` | Unused descriptor binding & dead helper-function eliminator keeping emitted SPIR-V/MSL/HLSL minimal for mobile/embedded drivers. | `WP-SHD-07` | `AT-SHD-12` |
| **`WP-SHD-26`** | **Polish & Proof** | `tests/test_msl_hlsl_golden_syntax.npk` | Golden snapshot & structural grammar validator for emitted MSL 3.x and HLSL SM 6.x outputs (verifying `packed_float3` padding, `[[buffer(N)]]` uniqueness, and `cbuffer` 16B register packing). | `WP-SHD-12`, `WP-SHD-13` | `AT-SHD-14`, `AT-SHD-15` |
| **`WP-SHD-27`** | **Polish & Proof** | `tests/test_generated_npk_nikos.sh` | Runs `npkc --extra-picky=no-wildx` AND `SROA -> ikos-pp -> ikos-analyzer` on the **compiler-generated** `*_refl.npk` and `*_cpu_fb.npk` files -> proves `npkshader`'s emitted Nitpick code is itself formally **`SAFE` (`0` errors, `0` warnings)**! | `WP-SHD-21`, `WP-SHD-22` | `AT-SHD-17`, `AT-SHD-24` |
| **`WP-SHD-28`** | **Polish & Proof** | `tests/test_reproducible_aot_builds.npk` | Compiles 40 shaders at `-O0` and `-O2` across shuffled hash seeds -> asserts 100% bit-for-bit identical `.npkshd`, `.spv`, `.metal`, `.hlsl`, `*_refl.npk`, and `*_cpu_fb.npk` outputs! | `WP-SHD-19` | `AT-SHD-20` |
| **`WP-SHD-29`** | **Polish & Proof** | `src/api_cli/ide_lsp_diagnostics.npk` | Fast incremental in-memory `check_npksl_diagnostics` entry point (`< 1 ms` per keystroke) powering live `UnderlineDeco::WavyDiagnostic` squiggles for `.npksl` files inside `nitpick-ide` (Anvil)! | `WP-SHD-07..10` | `AT-SHD-06` |
| **`WP-SHD-30`** | **Polish & Proof** | `tests/bench_compile_throughput.npk` | Benchmarks AOT compilation speed (`>= 50,000` lines/sec of `NpkSL` -> 5 targets on 1 x86_64 core at `-O2`, `< 2 ms` per UI shader). | `WP-SHD-19` | `AT-SHD-20` |
| **`WP-SHD-31`** | **Polish & Proof** | `roadmap/MILESTONES.md` | Complete 32-WP, 13-Port, 24-Gate signoff, CVE defense ledger, and Lavapipe <-> SIMD PSNR parity report. | `WP-SHD-20..30` | `AT-SHD-01..24` |
| **`WP-SHD-32`** | **Polish & Proof** | `README.md` | Complete `NpkSL` specification, `npkshaderc` CLI guide, host reflection workflow, and `@gui_fragment` failover tutorial. | `WP-SHD-31` | `AT-SHD-24` |

---

## 6. Machine-Checkable Acceptance Gates (`AT-SHD-01..24`)

1. **`AT-SHD-01` (100% Pure Nitpick & Zero-C++ Toolchain)**: Entire `npkshader` library and `npkshaderc` CLI compile with `npkc --extra-picky=no-wildx` using `0` C/C++ files and `0` `DEF-235` banned identifiers.
2. **`AT-SHD-02` (Inter-Pass `IrVerifier` Soundness)**: `verify_ir_module` validates SSA dominance, structured merge blocks, and exact operand types after every pass (`0` untyped/dangling IR nodes).
3. **`AT-SHD-03` (NIKOS Formal Soundness `SAFE`)**: Bounds-clamping, WGSL division sanitization, multi-API layout solver, and uniformity gate functions pass `SROA -> ikos-pp -> ikos-analyzer` with `0` errors and `0` warnings (`SAFE`).
4. **`AT-SHD-04` (Zero-Preprocessor & Zero-Implicit-Cast Frontend)**: `#define`/`#include` and implicit `i32 <-> u32 <-> f32` conversions reject with exact `line:col` diagnostics.
5. **`AT-SHD-05` (`CVE-2026-40393` Bounded AST & Struct Caps)**: Structs exceeding `128` members, ASTs deeper than `64` levels, or cyclic `import`s fail cleanly with `0` stack recursion.
6. **`AT-SHD-06` (`@gui_fragment` Purity Enforcement)**: `@gui_fragment` shaders attempting texture sampling, storage writes, atomics, or barriers fail typechecking at compile time.
7. **`AT-SHD-07` (GPU TDR Loop-Hang Immunity)**: Any `loop`/`while` without a static bound or `@max_trips(N)` fails compile; an infinite loop annotated `@max_trips(64)` terminates deterministically on Mesa `lavapipe` in 64 iterations (`0` hangs).
8. **`AT-SHD-08` (W3C WGSL Uniformity Enforcement)**: `dpdx`, `dpdy`, `fwidth`, `textureSample`, and `workgroupBarrier()` inside thread-divergent `if`/`switch`/`loop` blocks are 100% rejected.
9. **`AT-SHD-09` (Runtime Array & Texture OOB Clamping)**: Negative (`-5`) and out-of-bounds (`99999`) dynamic indices into fixed/runtime storage arrays and `textureLoad` coordinates clamp safely on GPU with `0` validation errors or OOB reads.
10. **`AT-SHD-10` (Division-by-Zero, `INT32_MIN / -1` & Shift-Mask Safety)**: Runtime `x / 0`, `INT32_MIN / -1`, and `x << 64u` execute with `0` SPIR-V/CPU traps and match WGSL semantics identically across Vulkan and CPU SIMD.
11. **`AT-SHD-11` (Cross-API `vec3` & `cbuffer` Layout Exactness)**: `place_vector_member` matches Vulkan 1.4 `scalarBlockLayout`, WGSL `std430`, Vulkan 1.3 `std140`, Metal `packed_float3`, and D3D12 HLSL `cbuffer` 16B register rules across 100% of test structs.
12. **`AT-SHD-12` (SPIR-V 1.6 Double-Validation)**: Every emitted SPIR-V binary passes both `npkshader`'s internal audit and `npkvulkan::validate_spirv_module` (`PORT-VK-05`) with entry-block hoisted variables and `LocalSizeId`.
13. **`AT-SHD-13` (Live Mesa `lavapipe` Vulkan 1.4 Execution)**: All 40 test vertex, fragment, `@gui_fragment`, and compute shaders compile into live Vulkan 1.4 PSOs and execute with `0` Khronos Validation Layer warnings.
14. **`AT-SHD-14` (MSL 3.x Flattened Slot & `packed_float3` Correctness)**: Emitted `.metal` files contain zero cross-stage `[[buffer(N)]]` collisions and zero unpadded 16-byte `metal::float3` offset drifts.
15. **`AT-SHD-15` (HLSL SM 6.x Register & RootConstant Correctness)**: Emitted `.hlsl` files map `(group G, binding B)` cleanly to `spaceG` and respect 16-byte `cbuffer` row boundaries.
16. **`AT-SHD-16` (Bit-Exact `.npk` Host Reflection Round-Trip)**: Generated `*_refl.npk` structs compile under `npkc --extra-picky=no-wildx`, avoid all 170 `DEF-235` banned keywords, and round-trip every field bit-for-bit to/from GPU compute buffers!
17. **`AT-SHD-17` (Generated `*_cpu_fb.npk` Compiles `--extra-picky=no-wildx`)**: 100% of Nitpick SIMD CPU tile files emitted by `emit_cpu_simd_fb.npk` compile cleanly under `npkc --extra-picky=no-wildx` with zero manual edits.
18. **`AT-SHD-18` (`@gui_fragment` Vulkan <-> `npkrender-fb` SIMD Visual Parity)**: All 5 `stdlib_ui_sdf` procedural UI shaders render within `PSNR >= 46.0 dB` (`max_channel_diff <= 3`) between `npkvulkan` (`lavapipe` float32) and `npkrender-fb` (`Q16.16` `simd<int32, 4>`).
19. **`AT-SHD-19` (`XXH64`-Protected `.npkshd` AOT Bundle)**: `npkshaderc` packages multi-target bundles cleanly and rejects corrupted `.npkshd` blobs before pipeline creation.
20. **`AT-SHD-20` (100% Bit-Reproducible AOT Builds)**: `npkshaderc` built at `-O0` and `-O2` emits byte-for-byte identical outputs across all 5 backends.
21. **`AT-SHD-21` (Live Custom-Shader GPU->FB Hot Failover)**: Killing `npkvk_drv` while rendering an active `@gui_fragment` OKLCH color picker seamlessly switches to the `npkshader`-generated `Q16.16` SIMD tile kernel on the same frame!
22. **`AT-SHD-22` (Push-Constant `256` B / `128` B Cap Enforcement)**: Shaders exceeding `256` B push constants (or `128` B under `--vulkan-version=1.3`) fail at compile time with exact byte-overflow breakdown.
23. **`AT-SHD-23` (`50,000`-Shader `DarthShader` AST+IR Fuzz Gate)**: 50k mutated AST and IR programs produce `0` compiler traps, `0` OOB accesses, and `0` invalid SPIR-V emissions.
24. **`AT-SHD-24` (Generated CPU-SIMD Code Formally Proven `SAFE` by NIKOS)**: Running `SROA -> ikos-pp -> ikos-analyzer` on the generated `*_refl.npk` and `*_cpu_fb.npk` modules produces `0` errors and `0` warnings (`SAFE`)!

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
