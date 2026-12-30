#!/usr/bin/env bash
# WP-SHD-27 (AT-SHD-17, AT-SHD-24): the generated *_spv.npk, *_refl.npk and *_cpu_fb.npk of the corpus and q16_rt.npk
# compile with npkc --extra-picky=no-wildx, hold no operator that could trap, and are proved by NIKOS. What is done is
# described in the script this runs.
set -euo pipefail
exec python3 -B "$(dirname "${BASH_SOURCE[0]}")/wp27_generated/wp27_generated.py" "$@"
