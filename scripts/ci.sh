#!/usr/bin/env bash
# scripts/ci.sh — npkshader full gate driver.
# Runs the Phase-0 seed, out-of-tree builder / NIKOS gate checks, and every landed WP suite.
# NIKOS is required locally; set NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners where IKOS/NIKOS
# is not installed (all -O0/-O2 functional, contract, and LLVM IR checks still run).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

allow_no_nikos="${NPKSHADER_ALLOW_NO_NIKOS:-0}"
has_nikos=0
if command -v "${IKOS_PP:-ikos-pp}" >/dev/null 2>&1 && command -v "${IKOS_ANALYZER:-ikos-analyzer}" >/dev/null 2>&1; then
    has_nikos=1
fi
if (( ! has_nikos )) && [[ "$allow_no_nikos" != "1" ]]; then
    echo "[ci] FAIL: ikos-pp / ikos-analyzer not found (set NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners)" >&2
    exit 1
fi

run_step() {
    local idx="$1" total="$2" label="$3"
    shift 3
    echo "=== [$idx/$total] $label ==="
    "$@"
}

TOTAL=29
if (( has_nikos )); then
    run_step 1 "$TOTAL" "Phase-0 seed (AT-SHD-03)" bash scripts/verify_seed.sh --require-nikos
else
    run_step 1 "$TOTAL" "Phase-0 seed (NIKOS skipped)" bash scripts/verify_seed.sh
fi
run_step 2 "$TOTAL" "WP-SHD-01 contracts & AT-SHD-01" python3 -B tests/wp01_ast_types/wp01_ast_types.py
run_step 3 "$TOTAL" "WP-SHD-02 NpkShaderIR & verify_ir_module (AT-SHD-02)" python3 -B tests/wp02_shader_ir/wp02_shader_ir.py
run_step 4 "$TOTAL" "WP-SHD-03 out-of-tree build & symbolic NIKOS (AT-SHD-03)" python3 -B tests/wp03_build_nikos/wp03_build_nikos.py
run_step 5 "$TOTAL" "WP-SHD-04 NpkSL/WGSL lexer (AT-SHD-04)" python3 -B tests/wp04_lexer_wgsl/wp04_lexer_wgsl.py
run_step 6 "$TOTAL" "WP-SHD-05 non-recursive parser, @if & import DAG (AT-SHD-04, AT-SHD-05)" python3 -B tests/wp05_parser_ast/wp05_parser_ast.py
run_step 7 "$TOTAL" "WP-SHD-06 frontend conformance & 35-shader corpus (AT-SHD-04, AT-SHD-05)" python3 -B tests/wp06_frontend_corpus/wp06_frontend_corpus.py
run_step 8 "$TOTAL" "WP-SHD-07 strict typechecker, @gui_fragment purity & 35-shader E2E (PORT-SHD-04, AT-SHD-06)" python3 -B tests/wp07_typechecker/wp07_typechecker.py
run_step 9 "$TOTAL" "WP-SHD-08 Passes S2/S3 uniformity & loop TDR guards (AT-SHD-07, AT-SHD-08)" python3 -B tests/wp08_uniformity_loops/wp08_uniformity_loops.py
run_step 10 "$TOTAL" "WP-SHD-09 Passes S1/S4 bounds, div/shift/cast & @gui_fragment pins (AT-SHD-09, AT-SHD-10)" python3 -B tests/wp09_bounds_arith_sanitize/wp09_bounds_arith_sanitize.py
run_step 11 "$TOTAL" "WP-SHD-10 scalar/std430/std140 layout solver & push-constant caps (AT-SHD-11, AT-SHD-22)" python3 -B tests/wp10_layout_solver/wp10_layout_solver.py
run_step 12 "$TOTAL" "WP-SHD-11 SPIR-V 1.6 emitter, self-check & goldens (PORT-SHD-06, AT-SHD-12)" python3 -B tests/wp11_emit_spirv/wp11_emit_spirv.py
run_step 13 "$TOTAL" "WP-SHD-14 *_refl.npk host structs, bindings & Q16.16 params (PORT-SHD-09, AT-SHD-16)" python3 -B tests/wp14_npk_reflection/wp14_npk_reflection.py
run_step 14 "$TOTAL" "WP-SHD-15 Q16.16 SIMD CPU kernels, range analysis & lavapipe references (PORT-SHD-10, AT-SHD-17)" python3 -B tests/wp15_cpu_kernel/wp15_cpu_kernel.py
run_step 15 "$TOTAL" "WP-SHD-16 UI shader library: embedding, deny_cpu_range & lavapipe references (PORT-SHD-12, AT-SHD-06, AT-SHD-18)" python3 -B tests/wp16_stdlib_ui/wp16_stdlib_ui.py
run_step 16 "$TOTAL" "WP-SHD-17 fuzzer: 50,000 programs, language rules & exact random kernels (AT-SHD-23)" python3 -B tests/wp17_fuzz/wp17_fuzz.py
run_step 17 "$TOTAL" "WP-SHD-23 SPIR-V disassembler & debug information (AT-SHD-12)" python3 -B tests/wp23_spirv_disasm/wp23_spirv_disasm.py
run_step 18 "$TOTAL" "WP-SHD-24 constant folder for GPU and CPU (AT-SHD-20, AT-SHD-25)" python3 -B tests/wp24_const_fold/wp24_const_fold.py
run_step 19 "$TOTAL" "WP-SHD-25 dead-code pruning that keeps every binding (AT-SHD-12)" python3 -B tests/wp25_dead_code/wp25_dead_code.py
run_step 20 "$TOTAL" "WP-SHD-29 editor diagnostics, the same as the compiler's (AT-SHD-04)" python3 -B tests/wp29_ide/wp29_ide.py
run_step 21 "$TOTAL" "WP-SHD-18 compiler driver & .npkshd bundles (PORT-SHD-11, AT-SHD-19)" python3 -B tests/wp18_driver/wp18_driver.py
run_step 22 "$TOTAL" "WP-SHD-19 npkshaderc command line (PORT-SHD-13, AT-SHD-19, AT-SHD-20)" python3 -B tests/wp19_cli/wp19_cli.py
run_step 23 "$TOTAL" "WP-SHD-28 reproducible builds (AT-SHD-20)" python3 -B tests/wp28_reproducible/wp28_reproducible.py
run_step 24 "$TOTAL" "WP-SHD-20 safety rules, Tier 0 (AT-SHD-07, AT-SHD-08, AT-SHD-22)" python3 -B tests/wp20_safety/wp20_safety.py
run_step 25 "$TOTAL" "WP-SHD-21 struct layouts, Tier 0 (AT-SHD-11, AT-SHD-16)" python3 -B tests/wp21_layout/wp21_layout.py
run_step 26 "$TOTAL" "WP-SHD-34 interpreter, the kernels' pixels bit for bit (PORT-SHD-15, AT-SHD-26)" python3 -B tests/wp34_interp/wp34_interp.py
run_step 27 "$TOTAL" "WP-SHD-27 generated modules under NIKOS (AT-SHD-17, AT-SHD-24)" bash tests/test_generated_npk_nikos.sh
run_step 28 "$TOTAL" "WP-SHD-33 Q16.16 scalar+SIMD runtime (AT-SHD-25)" python3 -B tests/wp33_q16_rt/wp33_q16_rt.py

if (( has_nikos )); then
    run_step 29 "$TOTAL" "NIKOS gate: 56 controls + prepared programs" python3 -B tests/nikos_gate.py
    echo "[ci] $TOTAL/$TOTAL GATES GREEN"
else
    echo "=== [29/$TOTAL] NIKOS gate controls: SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1) ==="
    echo "[ci] 28/$TOTAL GATES GREEN (1 SKIPPED: NIKOS; per-WP NIKOS harnesses also skipped)"
fi
