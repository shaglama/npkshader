# Performance baseline (`WP-SHD-30`, `AT-SHD-27`)

What `tests/wp30_bench/wp30_bench.py` measured on the machines named here, one core at `-O2`. The first section is the
reference machine. `--record` writes the section of the machine it runs on; without it, the script fails if a figure is
more than 1.5 times the recorded one. Both are fastest rounds, and are compared in units of a fixed piece of work that is
measured with them, so a busy machine is not a slow compiler.

## Intel(R) Xeon(R) Gold 6146 CPU @ 3.20GHz

- Measured 2026-12-30, one core of 16, governor not exposed (virtual machine), `-O2`
- Compiler: `npkc` at commit `2ab8d2c4b258d516400371dc8211d513b915d3cf`, LLVM 20.1.8

| What | Figure | |
| :--- | ---: | :--- |
| Compile: SPIR-V, `*_refl.npk`, `*_cpu_fb.npk` | 51,392 lines/s | 24.0 ms for the 40 shaders, 1235 lines |
| `check_npksl_diagnostics`, 287 lines | 4.0 ms | the five UI shaders as one module |
| `canvas_grid` | 137 ns per pixel | interpreted: 945 ns |
| `color_picker` | 407 ns per pixel | interpreted: 1,092 ns |
| `gauge` | 302 ns per pixel | interpreted: 964 ns |
| `shimmer` | 142 ns per pixel | interpreted: 621 ns |
| `sparkline` | 410 ns per pixel | interpreted: 2,489 ns |

<!-- {"calibration": 1310265, "lines": 1235, "compile": 24031199, "recheck_lines": 287, "recheck": 3981391, "kernel canvas_grid": 137.2, "interpreter canvas_grid": 945, "kernel color_picker": 407.3, "interpreter color_picker": 1092, "kernel gauge": 301.6, "interpreter gauge": 964, "kernel shimmer": 142.1, "interpreter shimmer": 621, "kernel sparkline": 410.1, "interpreter sparkline": 2489} -->
