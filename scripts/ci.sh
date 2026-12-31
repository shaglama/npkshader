#!/usr/bin/env bash
# scripts/ci.sh [--part K/N]
#
# Every gate of npkshader: the Phase-0 seed, the builder, and one suite for each work package. What a suite checks is
# written at its top. --part 2/3 runs every third step, beginning with the second: three machines share the work.
#
# NIKOS is needed. Where it is not installed, as on hosted runners, NPKSHADER_ALLOW_NO_NIKOS=1 leaves the proofs out and
# says so; everything else runs. Four suites run shaders on Vulkan: they need npkvulkan and Nitpick checked out beside this
# repository, a C compiler, Mesa's lavapipe and Khronos' validation layer. NPKSHADER_ALLOW_NO_GPU=1 leaves these out.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

part=1 parts=1
if (( $# > 0 )); then
    [[ $# == 2 && "$1" == --part && "$2" =~ ^([1-9])/([1-9])$ ]] && (( BASH_REMATCH[1] <= BASH_REMATCH[2] )) || {
        echo "usage: scripts/ci.sh [--part K/N]" >&2
        exit 2
    }
    part="${BASH_REMATCH[1]}" parts="${BASH_REMATCH[2]}"
fi

has_nikos=0
if command -v "${IKOS_PP:-ikos-pp}" >/dev/null 2>&1 && command -v "${IKOS_ANALYZER:-ikos-analyzer}" >/dev/null 2>&1; then
    has_nikos=1
elif [[ "${NPKSHADER_ALLOW_NO_NIKOS:-0}" != "1" ]]; then
    echo "[ci] FAIL: ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 to do without the proofs)" >&2
    exit 1
fi

has_gpu=1
if missing="$(python3 -B tests/gpu/gpu.py)" && [[ -n "$missing" ]]; then
    has_gpu=0
    if [[ "${NPKSHADER_ALLOW_NO_GPU:-0}" != "1" ]]; then
        echo "[ci] FAIL: $missing not found (set NPKSHADER_ALLOW_NO_GPU=1 to do without the suites on Vulkan)" >&2
        exit 1
    fi
fi

count=0 ran=0
step() { # label, command...
    count=$((count + 1))
    (( (count - 1) % parts == part - 1 )) || return 0
    echo "=== [$count] $1 ==="
    shift
    "$@"
    ran=$((ran + 1))
}

if (( has_nikos )); then
    step "Phase-0 seed (AT-SHD-03)" bash scripts/verify_seed.sh --require-nikos
else
    step "Phase-0 seed (AT-SHD-03), without NIKOS" bash scripts/verify_seed.sh
fi
step "WP-SHD-01 contracts & AT-SHD-01" python3 -B tests/wp01_ast_types/wp01_ast_types.py
step "WP-SHD-02 NpkShaderIR & verify_ir_module (AT-SHD-02)" python3 -B tests/wp02_shader_ir/wp02_shader_ir.py
step "WP-SHD-03 out-of-tree build & symbolic NIKOS (AT-SHD-03)" python3 -B tests/wp03_build_nikos/wp03_build_nikos.py
step "WP-SHD-04 NpkSL/WGSL lexer (AT-SHD-04)" python3 -B tests/wp04_lexer_wgsl/wp04_lexer_wgsl.py
step "WP-SHD-05 non-recursive parser, @if & import DAG (AT-SHD-04, AT-SHD-05)" python3 -B tests/wp05_parser_ast/wp05_parser_ast.py
step "WP-SHD-06 frontend conformance & 35-shader corpus (AT-SHD-04, AT-SHD-05)" python3 -B tests/wp06_frontend_corpus/wp06_frontend_corpus.py
step "WP-SHD-07 strict typechecker, @gui_fragment purity & 35-shader E2E (PORT-SHD-04, AT-SHD-06)" python3 -B tests/wp07_typechecker/wp07_typechecker.py
step "WP-SHD-08 Passes S2/S3 uniformity & loop TDR guards (AT-SHD-07, AT-SHD-08)" python3 -B tests/wp08_uniformity_loops/wp08_uniformity_loops.py
step "WP-SHD-09 Passes S1/S4 bounds, div/shift/cast & @gui_fragment pins (AT-SHD-09, AT-SHD-10)" python3 -B tests/wp09_bounds_arith_sanitize/wp09_bounds_arith_sanitize.py
step "WP-SHD-10 scalar/std430/std140 layout solver & push-constant caps (AT-SHD-11, AT-SHD-22)" python3 -B tests/wp10_layout_solver/wp10_layout_solver.py
step "WP-SHD-11 SPIR-V 1.6 emitter, self-check & goldens (PORT-SHD-06, AT-SHD-12)" python3 -B tests/wp11_emit_spirv/wp11_emit_spirv.py
step "WP-SHD-14 *_refl.npk host structs, bindings & Q16.16 params (PORT-SHD-09, AT-SHD-16)" python3 -B tests/wp14_npk_reflection/wp14_npk_reflection.py
step "WP-SHD-15 Q16.16 SIMD CPU kernels, range analysis & lavapipe references (PORT-SHD-10, AT-SHD-17)" python3 -B tests/wp15_cpu_kernel/wp15_cpu_kernel.py
step "WP-SHD-16 UI shader library: embedding, deny_cpu_range & lavapipe references (PORT-SHD-12, AT-SHD-06, AT-SHD-18)" python3 -B tests/wp16_stdlib_ui/wp16_stdlib_ui.py
step "WP-SHD-17 fuzzer: 50,000 programs, language rules & exact random kernels (AT-SHD-23)" python3 -B tests/wp17_fuzz/wp17_fuzz.py
step "WP-SHD-23 SPIR-V disassembler & debug information (AT-SHD-12)" python3 -B tests/wp23_spirv_disasm/wp23_spirv_disasm.py
step "WP-SHD-24 constant folder for GPU and CPU (AT-SHD-20, AT-SHD-25)" python3 -B tests/wp24_const_fold/wp24_const_fold.py
step "WP-SHD-25 dead-code pruning that keeps every binding (AT-SHD-12)" python3 -B tests/wp25_dead_code/wp25_dead_code.py
step "WP-SHD-29 editor diagnostics, the same as the compiler's (AT-SHD-04)" python3 -B tests/wp29_ide/wp29_ide.py
step "WP-SHD-18 compiler driver & .npkshd bundles (PORT-SHD-11, AT-SHD-19)" python3 -B tests/wp18_driver/wp18_driver.py
step "WP-SHD-19 npkshaderc command line (PORT-SHD-13, AT-SHD-19, AT-SHD-20)" python3 -B tests/wp19_cli/wp19_cli.py
step "WP-SHD-28 reproducible builds (AT-SHD-20)" python3 -B tests/wp28_reproducible/wp28_reproducible.py
step "WP-SHD-20 safety rules, Tier 0 (AT-SHD-07, AT-SHD-08, AT-SHD-22)" python3 -B tests/wp20_safety/wp20_safety.py
step "WP-SHD-21 struct layouts, Tier 0 (AT-SHD-11, AT-SHD-16)" python3 -B tests/wp21_layout/wp21_layout.py
step "WP-SHD-34 interpreter, the kernels' pixels bit for bit (PORT-SHD-15, AT-SHD-26)" python3 -B tests/wp34_interp/wp34_interp.py
step "WP-SHD-27 generated modules under NIKOS (AT-SHD-17, AT-SHD-24)" bash tests/test_generated_npk_nikos.sh
step "WP-SHD-30 speed, against the recorded figures (AT-SHD-27)" python3 -B tests/wp30_bench/wp30_bench.py
step "WP-SHD-33 Q16.16 scalar+SIMD runtime (AT-SHD-25)" python3 -B tests/wp33_q16_rt/wp33_q16_rt.py
if (( has_gpu )); then
    step "WP-SHD-20 safety rules on lavapipe (AT-SHD-07, AT-SHD-09, AT-SHD-10)" python3 -B tests/wp20_safety/wp20_lavapipe.py
    step "WP-SHD-21 struct layouts on lavapipe (AT-SHD-16)" python3 -B tests/wp21_layout/wp21_lavapipe.py
    step "WP-SHD-22 GPU against CPU kernels, and from one to the other (AT-SHD-13, AT-SHD-18, AT-SHD-21)" python3 -B tests/wp22_gui_parity/wp22_gui_parity.py
    step "WP-SHD-22 the rest of the corpus on lavapipe (AT-SHD-13)" python3 -B tests/wp22_gui_parity/wp22_corpus.py
else
    echo "[ci] the four suites on Vulkan are SKIPPED: $missing not found"
fi
if (( has_nikos )); then
    step "NIKOS gate: 56 controls + prepared programs" python3 -B tests/nikos_gate.py
    echo "[ci] $ran of $count GATES GREEN"
else
    echo "[ci] $ran of $count GATES GREEN; the NIKOS gate and the proofs in the suites were SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
fi
