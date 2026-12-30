#!/usr/bin/env python3
"""WP-SHD-06 (AT-SHD-04 & AT-SHD-05): Verifies tests/test_frontend_parser.npk & tests/corpus/*.npksl:
  - Asserts exactly 35 corpus shaders (8 vertex, 12 fragment, 10 compute, 5 @gui_fragment)
    with valid UTF-8, zero NUL bytes, and zero C preprocessor lines;
  - Compiles & runs tests/test_frontend_parser.npk at -O0 and -O2 against tests/corpus (exit 0),
    covering 64 exact IEEE-754 f32 bit patterns, zero implicit numeric collapsing, full Section-2.1
    rejection matrix, CVE-2026-40393 caps, 3-permutation import determinism, and all 35 corpus shaders;
  - Runs hardened scripts/verify_nikos.sh (SAFE, 0 errors, 0 unproven; skipped out loud only when
    NPKSHADER_ALLOW_NO_NIKOS=1 on hosted runners);
  - Runs 3 planted-fault controls on copies of corpus shaders (preprocessor #define, syntax fault,
    wrong stage) confirming test_frontend_parser catches every fault."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/build.sh"
VERIFY_NIKOS_SH = ROOT / "scripts/verify_nikos.sh"
PROG = ROOT / "tests/test_frontend_parser.npk"
CORPUS_DIR = ROOT / "tests/corpus"


def check_corpus_inventory() -> tuple[int, int, int, int, int]:
    files = sorted(CORPUS_DIR.glob("*.npksl"))
    assert len(files) == 35, f"expected 35 .npksl corpus files, found {len(files)}"
    v = [f for f in files if f.name.startswith("v")]
    fr = [f for f in files if f.name.startswith("f")]
    c = [f for f in files if f.name.startswith("c")]
    g = [f for f in files if f.name.startswith("g")]
    assert (len(v), len(fr), len(c), len(g)) == (8, 12, 10, 5), (
        f"expected (8v, 12f, 10c, 5g), found ({len(v)}v, {len(fr)}f, {len(c)}c, {len(g)}g)"
    )
    total_lines = 0
    for f in files:
        raw = f.read_bytes()
        assert b"\x00" not in raw, f"NUL byte in {f.name}"
        text = raw.decode("utf-8")
        assert "\n#" not in text and not text.startswith("#"), f"preprocessor line in {f.name}"
        total_lines += len(text.splitlines())
    return len(v), len(fr), len(c), len(g), total_lines


def ordered_corpus_paths(cdir: Path) -> list[str]:
    v = sorted(cdir.glob("v*.npksl"))
    fr = sorted(cdir.glob("f*.npksl"))
    c = sorted(cdir.glob("c*.npksl"))
    g = sorted(cdir.glob("g*.npksl"))
    return [str(p) for p in (*v, *fr, *c, *g)]


def check_planted_corpus_faults(bin_o0: Path) -> int:
    faults = [
        ("corpus_preprocessor_define", "v01_fullscreen_triangle.npksl", "#define BAD 1\n"),
        ("corpus_syntax_error", "f03_dual_source_lcd_text.npksl", "fn broken( { }\n"),
        ("corpus_bad_stage", "g01_gui_class_a_rings.npksl", None),
    ]
    with tempfile.TemporaryDirectory(prefix="npkshader-wp06-mut-") as tmp:
        for name, target_file, inject in faults:
            cdir = Path(tmp) / name
            shutil.copytree(CORPUS_DIR, cdir)
            fp = cdir / target_file
            txt = fp.read_text(encoding="utf-8")
            if inject is not None:
                fp.write_text(inject + txt, encoding="utf-8")
            else:
                assert "\n@gui_fragment\n" in txt
                fp.write_text(txt.replace("\n@gui_fragment\n", "\n@fragment\n", 1), encoding="utf-8")
            r = subprocess.run([str(bin_o0), *ordered_corpus_paths(cdir)], capture_output=True, check=False)
            assert r.returncode != 0, f"planted corpus fault {name} unexpectedly exited 0!"
    return len(faults)


def main() -> None:
    nv, nf, nc, ng, total_lines = check_corpus_inventory()
    corpus_args = ordered_corpus_paths(CORPUS_DIR)
    with tempfile.TemporaryDirectory(prefix="npkshader-wp06-") as tmp:
        res = subprocess.run(
            [str(BUILD_SH), "-o", tmp, str(PROG)],
            text=True,
            capture_output=True,
            check=True,
        )
        prefix = Path(res.stdout.strip())
        for suffix in (".O0", ".O2"):
            r = subprocess.run([f"{prefix}{suffix}", *corpus_args], check=False)
            assert r.returncode == 0, f"{prefix.name}{suffix} exited {r.returncode}"

        n_faults = check_planted_corpus_faults(Path(f"{prefix}.O0"))

        rn = subprocess.run(
            [str(VERIFY_NIKOS_SH), f"{prefix}.ll"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert rn.returncode == 0, f"verify_nikos.sh failed:\n{rn.stdout}\n{rn.stderr}"
        if "SKIPPED" in rn.stdout:
            nikos_note = "NIKOS SKIPPED (NPKSHADER_ALLOW_NO_NIKOS=1)"
        else:
            assert "The program is SAFE on this entry point" in rn.stdout, rn.stdout
            assert "0 errors, 0 unproven" in rn.stdout, rn.stdout
            safe_line = next(ln for ln in rn.stdout.splitlines() if "The program is SAFE" in ln)
            nikos_note = safe_line.split(":", 1)[1].strip()

    print(
        f"WP-SHD-06 PASS (AT-SHD-04 & AT-SHD-05): 64 exact f32 bit patterns + Section-2.1 exclusion matrix + "
        f"CVE-2026-40393 caps + 35-shader corpus ({nv}v/{nf}f/{nc}c/{ng}g, {total_lines} lines, "
        f"-O0/-O2 exit 0, {n_faults}/{n_faults} planted corpus faults caught, {nikos_note})"
    )


if __name__ == "__main__":
    main()
