#!/usr/bin/env bash
# examples/badge/run.sh NPKSHADERC [DIR]: compiles badge.npksl, builds badge.npk with what comes out, and draws DIR/badge.ppm.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
tool="$(realpath "${1:?usage: examples/badge/run.sh NPKSHADERC [DIR]}")"
out="${2:-$repo/build/badge}"
mkdir -p "$out"

# The shader, as a Nitpick module with its host struct and one with its kernel. The kernel's runtime lies beside them.
"$tool" --target=npk-refl,npk-cpu-simd -o "$out" "$here/badge.npksl"
cp "$repo/src/rt/q16_rt.npk" "$here/badge.npk" "$out"

program="$("$repo/scripts/build.sh" -o "$out/bin" "$out/badge.npk")"
"$program.O2" "$out/badge.ppm"
echo "$out/badge.ppm"
