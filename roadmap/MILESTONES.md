# Where npkshader stands

`WP-SHD-31`. State of 2026-12-31. The packages, ports and gates are those of the [blueprint](../research/NPKSHADER-MASTER-BLUEPRINT.md), sections 4 to 6. "Tier 0" means: checked without another library of the stack.

**In short.** 31 of 34 work packages are done, and 25 of 27 gates hold. The rest belongs to the Metal and Direct3D wave. "On lavapipe" means: on Mesa's Vulkan for the CPU, by way of
[npkvulkan](https://github.com/shaglama/npkvulkan) and with Khronos' validation layer listening. Nobody has tried a graphics card yet.

## Work packages

| | Packages |
|---|---|
| Done | `WP-SHD-01` to `-11`, `-14` to `-25`, `-27` to `-34` |
| Deferred to Wave `F2` | `-12` MSL, `-13` HLSL, `-26` their tests |

## Ports

| Port | | State |
|---|---|---|
| `PORT-SHD-01`, `-02` | Contracts, the intermediate representation and its checker | Done |
| `PORT-SHD-03`, `-04`, `-05` | Lexer and parser, types and safety passes, memory layout | Done |
| `PORT-SHD-06` | SPIR-V 1.6, disassembler | Done |
| `PORT-SHD-07`, `-08` | MSL, HLSL | Deferred |
| `PORT-SHD-09`, `-10` | Host modules, CPU kernels | Done |
| `PORT-SHD-11`, `-12`, `-13` | Driver and bundles, UI shaders, `npkshaderc` | Done |
| `PORT-SHD-14`, `-15` | `Q16.16` runtime, interpreter | Done |

## Gates

| Gate | | State | Checked by |
|---|---|---|---|
| `AT-SHD-01` | Nitpick only, no executable memory | Holds | every suite; `wp01` scans the tree |
| `AT-SHD-02` | The representation is checked after every pass | Holds | `wp02`, `wp17` |
| `AT-SHD-03` | NIKOS proves the safety functions | Holds | `wp03` to `wp15`, `wp23`, `wp24` |
| `AT-SHD-04` | No preprocessor, no implicit conversion, every mistake reported | Holds | `wp04` to `wp07`, `wp29` |
| `AT-SHD-05` | Caps on structs, nesting, imports, recursion | Holds | `wp05`, `wp06`, `wp20` |
| `AT-SHD-06` | What a `@gui_fragment` may do | Holds | `wp07`, `wp16` |
| `AT-SHD-07` | Every loop ends | Holds, on lavapipe too | `wp08`, `wp20` |
| `AT-SHD-08` | Uniformity | Holds | `wp08`, `wp20` |
| `AT-SHD-09` | Indices stay inside | Holds, on lavapipe too | `wp09`, `wp20`, `wp34` |
| `AT-SHD-10` | Division, shifts, conversions | Holds, on lavapipe too | `wp09`, `wp15`, `wp20`, `wp34` |
| `AT-SHD-11` | Layouts | Holds | `wp10`, `wp21` |
| `AT-SHD-12` | SPIR-V, checked twice | Holds | `wp11`, `wp23`, `wp25` |
| `AT-SHD-13` | All shaders run on Vulkan 1.4 | Holds on lavapipe | `wp22` |
| `AT-SHD-14`, `-15` | MSL, HLSL | Deferred | |
| `AT-SHD-16` | Host structs | Holds, and on the way through lavapipe and back | `wp14`, `wp21` |
| `AT-SHD-17` | Generated kernels compile as they are | Holds | `wp15`, `wp27` |
| `AT-SHD-18` | GPU and CPU draw the same | Holds, on lavapipe and against recorded pictures | `wp15`, `wp16`, `wp22` |
| `AT-SHD-19` | Bundles and command line | Holds | `wp18`, `wp19` |
| `AT-SHD-20` | Reproducible | Holds | `wp19`, `wp28` |
| `AT-SHD-21` | From GPU to CPU between two frames | Holds on lavapipe, with the driver's process killed in between | `wp22` |
| `AT-SHD-22` | Push constants | Holds | `wp10`, `wp20` |
| `AT-SHD-23` | Fuzzing | Holds | `wp17` |
| `AT-SHD-24` | Generated code can't trap | Holds | `wp27` |
| `AT-SHD-25` | The runtime is exact enough, and its two forms agree | Holds | `wp24`, `wp33` |
| `AT-SHD-26` | Interpreter and kernels agree | Holds | `wp34` |
| `AT-SHD-27` | Speed | Holds | `wp30` |

## GPU against CPU

The kernels' pictures against those that Mesa's lavapipe draws from this compiler's SPIR-V. `wp22` draws them anew each time; for machines without Vulkan, `tests/golden` has them recorded.

| Shader | Pictures | Largest difference of a channel | Lowest PSNR |
|---|---:|---:|---:|
| `canvas_grid` | 6 | 1 | 88.3 dB |
| `color_picker` | 6 | 1 | 72.4 dB |
| `gauge` | 18 | 1 | 65.4 dB |
| `shimmer` | 18 | 1 | 69.1 dB |
| `sparkline` | 6 | 1 | 60.3 dB |

The limits are 3 and 46 dB. The corpus shaders of the same class are within 1 as well. Shaders with hard edges can put a single pixel on the other side: `gui_checker` does with 0.4 % of its pixels, 2 % are allowed.

## The SPIR-V, by others

- **`spirv-val`** (SPIRV-Tools 2026.1): 103 modules of the corpus and the test shaders, for Vulkan 1.3 and 1.4; 338 modules from bundles; 52 with debug information; 99 after folding; and 25,791 of random programs. None is refused.
- **lavapipe** (Mesa 26.2.4), in every run of the tests: 32,670 results of operators at the edges of their types, 14 loops that would never end, 990 reads and writes with indices from far below to far above, 45 texels; 200 random structs copied
  from uniform to storage buffers in both layouts, 15,424 numbers, with their padding untouched; all 30 vertex, fragment and compute shaders of the corpus, whose 81,680 numbers are compared with a second calculation; and 194 pictures of 21
  `@gui_fragment` kernels beside their CPU's.
- **npkvulkan** checks every one of these modules before its driver sees it, and **Khronos' validation layer** has nothing to say about any of them.

## Known vulnerabilities of other shader compilers

What was behind them, and what stands in its way here. The entries are explained in section 2.3 of the blueprint.

| | Behind it | Here |
|---|---|---|
| `CVE-2026-40393`, Mesa | A size from the shader decides an allocation | Every count has a cap that is checked before anything grows; `wp20` goes one past each |
| `CVE-2026-14423`, Tint | One type taken for another inside the compiler | One representation without casts, checked after every pass; `wp17` sets its fields to anything and nothing gets through |
| `CVE-2026-14392`, Tint | A write out of bounds in a compiler that runs at run time | Nitpick checks indices, and programs that ship contain no compiler |
| `CVE-2025-6558`, ANGLE | Odd input handed on to the driver | What isn't in the language is refused, and `npkvulkan` validates every module once more |

## Things to know

- A cast of exactly -32,768.0 to `i32` in a kernel gives the smallest integer: the number stands for everything below the range too.
- A hard edge exactly in the middle of a pixel can fall to either side of it, and one of a straight pattern does so for a whole column: `gui_checker` in a picture 97 pixels wide differs in more than the 2 % that class B allows. At the sizes in the
  tests it doesn't. Antialiased edges have nothing of the kind.
- The CPU sees a value of a `sparkline` that is much wider than it has samples a little less exactly than class A allows. No picture in the tests is that wide.
- Checking the representation takes time that grows with the square of the number of blocks. At the limit of 65,536 instructions that is some tenths of a second.
- `bool` has no `&` and `|`, which WGSL allows for evaluating both sides whatever the first one is.
- Nitpick's runtime gives large blocks back to the system at once. A third of the compiler's time goes there; a cache in the runtime would make small shaders that much faster.
