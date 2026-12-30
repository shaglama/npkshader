# npkshaderc

    npkshaderc [options] FILE.npksl...

One static program without dependencies. For each file it writes what the targets ask for, into one directory. A file with an error gives nothing, and doesn't stop the others.

## What it writes

| `--target=` | For `NAME.npksl` | |
|---|---|---|
| `spirv16` | `NAME.spv` | SPIR-V 1.6 with all vertex, fragment and compute entry points |
| | `NAME.ENTRY.spv` | one module for each `@gui_fragment`, whose entry point is `main` |
| | `NAME.vert.spv` | the vertex stage that goes with them: one triangle over the whole target |
| `npk-spv` | `NAME_spv.npk` | the same words as constants of a Nitpick module |
| `npk-refl` | `NAME_refl.npk` | structs, sizes, offsets and bindings for the host program |
| `npk-cpu-simd` | `NAME_cpu_fb.npk` | a CPU kernel for each `@gui_fragment`. It imports `NAME_refl.npk` |
| `npkshd` | `NAME.npkshd` | a bundle of all that is asked for, with a checksum |

Several targets go with commas between them. Without the option it's `spirv16,npk-refl`. `msl` and `hlsl` are planned; asking for them says so.

A character that can't be in the name of a Nitpick module becomes `_`: `my-ui.npksl` makes `my_ui_refl.npk`.

## Options

| | |
|---|---|
| `-o DIR` | Where the files go. It has to exist. Default: the current directory |
| `-I DIR` | Where imported modules are, after the directory of the file itself. Can be given several times |
| `--layout=scalar` | Blocks without padding, as the host has them. The device needs `scalarBlockLayout`, which every Vulkan 1.4 device has. The default |
| `--layout=std` | `std140` for uniform blocks, `std430` for storage and push constants. Works on every device |
| `--vulkan-version=1.4`, `=1.3` | 256 or 128 bytes of push constants. Default: 1.4 |
| `--rt-import=PATH` | How generated modules import `q16_rt.npk`. Default: `./q16_rt.npk` |
| `--feature=NAME`, `=NAME=false` | A name for [`@if`](LANGUAGE.md#modules-and-if). Can be given several times |
| `--deny=cpu-range` | A value that could leave the range of the CPU kernel is an error instead of a warning |
| `--max-total-trips=N` | Loop rounds of one invocation, if 16,777,216 are too many |
| `--debug` | Names, lines and the source text in the SPIR-V, for RenderDoc and other debuggers |
| `--check` | Writes nothing. Compares with the files that are there, and fails if one is missing or differs |
| `--diagnostics=json` | One JSON document on standard output instead of text on standard error |
| `--help`, `--version` | |
| `--` | What follows are files, even with a `-` in front |

The exit code is 0 if all is well, 1 if a shader has an error or `--check` finds a difference, and 2 if an option is wrong or a file can't be read or written.

The files depend on nothing but the sources and the options: not on the machine, the directory, the time or the order of the files.

## Messages

    ui/badge.npksl:24:59: warning: result can reach -134217728 and 134217727, outside the CPU kernel's Q16.16 range of -32768 to 32768 [WShdCpuRange]
        let filled = saturate((params.progress - along) * 2.0 * half_size.x + EDGE);
                                                              ^

File, line, column, then what's wrong, and a code. One mistake is one message: what only follows from it isn't mentioned. After 64 messages the compiler stops counting.

With `--diagnostics=json`:

```json
{"ok": false, "files": [],
 "diagnostics": [{"file": "a.npksl", "line": 3, "column": 10, "offset": 41, "length": 3, "severity": "error",
                  "code": "EShdType", "message": "undeclared identifier: nix"}]}
```

| Code | |
|---|---|
| `EShdLex`, `EShdParse` | It isn't NpkSL |
| `EShdUnsupported` | It's WGSL, but not NpkSL |
| `EShdImport` | A module is missing, imports itself, or doesn't declare what's imported from it. Also: a file that can't be read or written |
| `EShdType` | Types that don't fit, unknown names, wrong attributes |
| `EShdRecursion` | A function that calls itself, or calls more than 16 deep |
| `EShdLoopBound` | A loop without a bound, or too many rounds |
| `EShdUniformity` | A derivative, `textureSample` or barrier where invocations may have parted |
| `EShdPurity` | Something a `@gui_fragment` can't do, or a built-in function in the wrong stage |
| `EShdLimit`, `EShdModuleTooLarge` | One of the [limits](LANGUAGE.md#limits) |
| `EShdLayout` | A type that can't be in a buffer |
| `WShdCpuRange`, `EShdCpuRange` | A value that could leave the range of the CPU kernel |
| `EShdTargetDeferred` | `msl` or `hlsl` |
| `EShdCheckMismatch` | `--check` found a difference |
| `EShdIrInvalid` | A mistake in the compiler. Please report it |

## In a build

Generated Nitpick modules are source files of the program that uses them. Either the build makes them each time, or they're checked in and the build makes sure they're up to date:

```sh
npkshaderc --target=npk-spv,npk-refl,npk-cpu-simd -o src/shaders ui/*.npksl
npkshaderc --target=npk-spv,npk-refl,npk-cpu-simd -o src/shaders --check ui/*.npksl
```
