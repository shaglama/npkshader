Model: Neon
Date: 2026-12-27

# `shaglama/npkshader` Phase-0 Bootstrap Checklist

- **Upstream Repository**: `https://github.com/shaglama/npkshader` (skeleton commit `d73e5f1fb6e25599b7ed6a45162ca75cbdd36c33`)
- **Ecosystem Build Tier**: `Tier 0` (Linux-only)
- **Scope**: `34` Work Packages | `15` Frozen Interface Ports | `27` Acceptance Gates

## Included Blueprints
- `research/NPKSHADER-MASTER-BLUEPRINT.md`

## Phase-0 Seeds

Each seed compiles with `npkc --extra-picky=no-wildx`, links and exits `0` at `-O0` and `-O2`. A NIKOS pass covers the calls the seed's harness makes with its fixed arguments; it does not cover every input or Nitpick's own traps (`IntOverflow`, `ShiftRange`, ...). See the header of `scripts/verify_seed.sh`.

- `src/seed/npkshader_seed.npk`: NIKOS `0` errors, `0` warnings (`264` checks: `56` `Ok`, `208` `Unreachable`)

## Quick Verification Command
```bash
./scripts/verify_seed.sh                  # skips NIKOS, out loud, when it is not installed
./scripts/verify_seed.sh --require-nikos  # CI and before landing
```
