#!/usr/bin/env python3
"""WP-SHD-19 (PORT-SHD-13, AT-SHD-19, AT-SHD-20): verifies `npkshaderc`, src/api_cli/npkshaderc_main.npk, as a user has it.

  - It is built with scripts/build.sh at -O0 and -O2, and both write the same files for every shader of the corpus and of
    src/api_cli/stdlib_ui with every target; the bundles hash to tests/golden/bundles.txt, so they are the driver's.
  - Every option of `--help` does what it says, and every wrong command line is refused with exit code 2 and a message.
  - Imports are found beside the file and in the `-I` directories, in that order, `a::b` in `a/b.npksl`, and never outside.
    A module sees what it imports and nothing else.
  - `--check` passes on what was written, and fails when a byte of any file changes or a file is missing.
  - Messages name the file, the line and the column and mark the place; `--diagnostics=json` is JSON with the same facts.
  - Nothing is written for a shader with an error. A file that cannot be read or written is exit code 2.
  - Every fenced `npksl` block of README.md and docs/ compiles without a message (AT-SHD-19), and examples/badge works.
  - No float, indirect call or recursion in the IR."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/wp11_emit_spirv"))
import wp11_emit_spirv as emitter  # noqa: E402

PROG = ROOT / "src/api_cli/npkshaderc_main.npk"
BUNDLES = ROOT / "tests/golden/bundles.txt"
ALL = "--target=spirv16,npk-spv,npk-refl,npkshd"
GUI = "@gui_fragment\nfn glow(uv: vec2<f32>, r: vec2<f32>, t: f32) -> vec4<f32> { return vec4<f32>(uv, 0.5, 1.0); }\n"
COMPUTE = "@compute @workgroup_size(1)\nfn cs() { }\n"


class Tool:
    def __init__(self, binary: Path, home: Path) -> None:
        self.binary, self.home = binary, home
        home.mkdir()

    def file(self, name: str, text: str) -> str:
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return name

    def run(self, *args: object, code: int = 0) -> tuple[str, str]:
        """Standard output and standard error of a run with that exit code."""
        r = subprocess.run([str(self.binary), *map(str, args)], text=True, capture_output=True, cwd=self.home, check=False)
        assert r.returncode == code, f"npkshaderc {' '.join(map(str, args))}: exit {r.returncode}, not {code}\n{r.stdout}{r.stderr}"
        return r.stdout, r.stderr

    def files(self, directory: str) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted((self.home / directory).iterdir())}


def check_corpus(tool: Tool) -> dict[str, bytes]:
    gui = [p for p in emitter.CORPUS if "@gui_fragment" in p.read_text()]
    (tool.home / "corpus").mkdir()
    assert tool.run("-o", "corpus", ALL, *(p for p in emitter.CORPUS if p not in gui)) == ("", "")
    tool.run("-o", "corpus", ALL + ",npk-cpu-simd", *gui)
    files = tool.files("corpus")
    golden = {name: digest for digest, how, name in map(str.split, BUNDLES.read_text().splitlines()) if how == "s4"}
    for p in emitter.CORPUS:
        digest = int.from_bytes(files[f"{p.stem}.npkshd"][16:24], "little")
        assert f"{digest:016x}" == golden[p.stem], f"{p.stem}.npkshd is not the driver's"
    return files


def check_options(tool: Tool) -> int:
    count = 0

    def refused(message: str, *args: object) -> None:
        nonlocal count
        out, err = tool.run(*args, code=2)
        assert out == "" and err.startswith("npkshaderc: ") and message in err and err.count("\n") == 1, f"{args}: {err!r}"
        count += 1

    a = tool.file("a.npksl", GUI)
    version = tomllib.loads((ROOT / "nitpick.toml").read_text())["project"]["version"]
    assert tool.run("--version")[0].startswith(f"npkshaderc {version} ")
    text = tool.run("--help")[0]
    assert tool.run("-h")[0] == text and text.startswith("Usage: npkshaderc [options] FILE.npksl...\n") and max(map(len, text.splitlines())) <= 120
    source = PROG.read_text()
    for option in sorted(set(re.findall(r'"(--?[A-Za-z][a-z-]*)=?', source))):
        assert option in text or option == "-h", f"--help does not mention {option}"

    refused("no input file")
    refused("no input file", "--layout=std")
    refused("unknown option", "--frobnicate", a)
    refused("unknown option", "--layout=std430", a)
    refused("unknown option", "-x", a)
    refused("unknown target: spirv", "--target=spirv", a)
    refused("unknown target: ", "--target=spirv16,,npkshd", a)
    refused("a directory has to follow", a, "-o")
    refused("not a path", "--rt-import=a\"b.npk", a)
    refused("a feature is", "--feature=1X", a)
    refused("a feature is", "--feature=X=yes", a)
    refused("a number from 1 to", "--max-total-trips=0", a)
    refused("a number from 1 to", "--max-total-trips=99999999", a)
    refused("a number from 1 to", "--max-total-trips=12x", a)
    refused("two inputs would write the same files", a, tool.file("sub/a.npksl", GUI))

    # Targets, one by one.
    names = {"spirv16": {"a.glow.spv", "a.vert.spv"}, "npk-spv": {"a_spv.npk"}, "npk-refl": {"a_refl.npk"}, "npk-cpu-simd": {"a_cpu_fb.npk"}, "npkshd": {"a.npkshd"}}
    for target, want in names.items():
        (tool.home / target).mkdir()
        tool.run(f"--target={target}", "-o", target, a)
        assert set(tool.files(target)) == want, (target, set(tool.files(target)))
    (tool.home / "usual").mkdir()
    tool.run("-o", "usual/", a)
    assert set(tool.files("usual")) == names["spirv16"] | names["npk-refl"]
    out, err = tool.run("--target=msl", a, code=1)
    assert "[EShdTargetDeferred]" in err

    # A shader for which each option matters.
    b = tool.file("b.npksl", """struct Block { m: mat3x3<f32>, k: f32, };
@group(0) @binding(0) var<uniform> u: Block;
struct Push { a: array<vec4<f32>, 9>, };
@if(PUSH) @push_constant var pc: Push;
@fragment
fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  var c = vec4<f32>(u.m[0], u.k);
  for (var i = 0; i < 100; i++) { c += vec4<f32>(uv, uv); }
  @if(PUSH) { c += pc.a[1]; }
  return c;
}
""")
    for d in ("scalar", "std", "debug", "push"):
        (tool.home / d).mkdir()
    tool.run("--feature=PUSH=false", "--target=spirv16,npkshd", "-o", "scalar", b)
    tool.run("--feature=PUSH=false", "--target=spirv16,npkshd", "--layout=std", "--vulkan-version=1.3", "-o", "std", b)
    scalar, std = tool.files("scalar"), tool.files("std")
    assert (scalar["b.npkshd"][12], std["b.npkshd"][12]) == (0, 3) and scalar["b.spv"] != std["b.spv"]
    tool.run("--feature=PUSH=false", "--target=spirv16", "--debug", "-o", "debug", b)
    assert b"c += vec4<f32>(uv, uv);" in tool.files("debug")["b.spv"] and b"uv, uv" not in scalar["b.spv"]
    # Where it is called from and how the file is named leave no trace, with names and lines in it neither.
    for how, name in enumerate((tool.home / b, f"./{b}", f"sub/../{b}")):
        (tool.home / f"debug{how}").mkdir()
        tool.run("--feature=PUSH=false", "--target=spirv16", "--debug", "-o", tool.home / f"debug{how}", name)
        assert tool.files(f"debug{how}") == tool.files("debug"), f"another path to the file: {name}"
    tool.run("--feature=PUSH", "-o", "push", b)
    assert "[EShdLimit]" in tool.run("--feature=PUSH=true", "--vulkan-version=1.3", "-o", "push", b, code=1)[1]
    assert "[EShdLoopBound]" in tool.run("--feature=PUSH=false", "--max-total-trips=99", "-o", "push", b, code=1)[1]
    tool.run("--feature=PUSH=false", "--max-total-trips=100", "-o", "push", b)

    far = tool.file("far.npksl", "@gui_fragment\nfn g(uv: vec2<f32>, r: vec2<f32>, t: f32) -> vec4<f32> {\n  return vec4<f32>(fract(r.x * r.y));\n}\n")
    (tool.home / "far").mkdir()
    err = tool.run("--target=npk-cpu-simd", "-o", "far", far)[1]
    assert err.startswith("far.npksl:3:30: warning: ") and "[WShdCpuRange]" in err and (tool.home / "far/far_cpu_fb.npk").is_file()
    assert " error: " in tool.run("--target=npk-cpu-simd", "--deny=cpu-range", "-o", "far", far, code=1)[1]

    tool.file("p.npksl", "struct P { k: f32, };\n" + GUI.replace("t: f32)", "t: f32, p: P)").replace("0.5", "p.k"))
    (tool.home / "rt").mkdir()
    tool.run("--target=npk-refl,npk-cpu-simd", "--rt-import=../lib/q16_rt.npk", "-o", "rt", "p.npksl")
    assert all(b'"../lib/q16_rt.npk"' in data for data in tool.files("rt").values())
    tool.run("--", tool.file("-odd-.npksl", COMPUTE))
    assert (tool.home / "-odd-.spv").is_file() and (tool.home / "_odd__refl.npk").is_file()
    return count


def check_imports(tool: Tool) -> None:
    use = "import {0};\nimport deep::er::{{two}};\n" + COMPUTE.replace("{ }", "{{ let x = one() + two(); }}")
    root = tool.file("im/root.npksl", use.format("near"))
    tool.file("im/near.npksl", "fn one() -> f32 { return 1.0; }\n")
    tool.file("lib1/deep/er.npksl", "import base;\nfn two() -> f32 { return base(); }\n")
    tool.file("lib2/deep/er.npksl", "fn two() -> f32 { return 1; }\n")         # shadowed by lib1
    tool.file("lib2/near.npksl", "fn one() -> f32 { return 1; }\n")            # shadowed by the file's own directory
    tool.file("lib2/base.npksl", "fn base() -> f32 { return 2.0; }\n")
    (tool.home / "im/out").mkdir()
    tool.run("-I", "lib1", "-I", "lib2/", "-o", "im/out", root)
    # A mistake in an imported module is shown there.
    err = tool.run("-I", "lib2", "-I", "lib1", "-o", "im/out", root, code=1)[1]
    assert err.startswith("lib2/deep/er.npksl:1:26: error: ") and "\n    fn two() -> f32 { return 1; }\n                             ^\n" in err, err
    err = tool.run("-I", "lib1", "-o", "im/out", root, code=1)[1]
    assert err.startswith("lib1/deep/er.npksl:1:1: error: imported module not found: base [EShdImport]\n"), err
    tool.file("secret.npksl", "fn one() -> f32 { return 1.0; }\n")
    for name in ("..::secret", ".secret", "a/../../secret", "/etc/passwd"):
        bad = tool.file("im/bad.npksl", f"import {name};\n" + COMPUTE)
        assert " error: " in tool.run("-o", "im/out", bad, code=1)[1]
    assert not (tool.home / "im/out/bad.spv").exists()

    # A module sees what it imports, and nothing else; a qualifier is the last part of a module's name.
    tool.file("im/ui/tone.npksl", "const WARM = 2.0;\nstruct Hue { a: f32, };\nfn tone(x: f32) -> f32 { return x * WARM; }\n")
    tool.file("im/through.npksl", "import ui::tone;\nfn twice(x: f32) -> f32 { return tone(tone(x)); }\n")
    hidden = " (module ui::tone declares it, but it is not imported here)"
    for imports, uses, want in (
        ("import ui::tone;", "var h: Hue; h.a = tone(WARM) + tone::tone(tone::WARM); var g: tone::Hue; g = tone::Hue(h.a);", ""),
        ("import ui::tone;", "let WARM = 1; let x = WARM + 1; let y = tone::WARM + 1.0;", ""),
        ("import ui::tone::{tone, WARM};", "let x = tone(WARM); let y = array<f32, i32(WARM)>(1.0, x);", ""),
        ("import ui::tone::WARM;", "let x = tone::WARM;", ""),
        ("import through;", "let x = twice(1.0);", ""),
        ("import ui::tone::{WARM};", "let x = tone(1.0);", "unknown function or disallowed built-in: tone" + hidden),
        ("import ui::tone::{WARM};", "let x = tone::tone(1.0);", "nothing is imported from module tone under the name tone"),
        ("import ui::tone::{WARM};", "var h: Hue;", "unknown type name: Hue" + hidden),
        ("import through;", "let x = WARM;", "undeclared identifier: WARM" + hidden),
        ("import through;", "let x = tone::WARM;", "no module is imported here under the name tone"),
        ("import ui::tone;", "let x = tone::max(1.0, 2.0);", "nothing is imported from module tone under the name max"),
        ("import ui::tone;", "let x = colour::tone(1.0);", "no module is imported here under the name colour"),
        ("import ui::tone::{cold};", "let x = cold;", "module ui::tone does not declare cold"),
        ("import ui::tone; const WARM = 1.0;", "let x = WARM;", "name declared twice at module scope: WARM"),
    ):
        name = tool.file("im/scope.npksl", f"{imports}\n" + COMPUTE.replace("{ }", f"{{ {uses} }}"))
        err = tool.run("-o", "im/out", name, code=1 if want else 0)[1]
        got = re.findall(r" error: (.*) \[EShd\w+\]$", err, re.M)
        assert got == ([want] if want else []), f"{imports} {uses}: {got}"


def check_check(tool: Tool) -> int:
    a, b = tool.file("c/one.npksl", GUI), tool.file("c/two.npksl", COMPUTE)
    (tool.home / "gen").mkdir()
    args = (ALL, "-o", "gen", a, b)
    err = tool.run("--check", *args, code=1)[1]
    assert err.count("the file is missing") == 9 and not tool.files("gen"), err
    tool.run(*args)
    before = tool.files("gen")
    assert tool.run("--check", *args) == ("", "") and tool.files("gen") == before and len(before) == 9
    for name, data in before.items():
        path = tool.home / "gen" / name
        for changed in (data[:-1] + bytes([data[-1] ^ 1]), bytes([data[0] ^ 32]) + data[1:], data + b"\n", data[:-1], b""):
            path.write_bytes(changed)
            err = tool.run("--check", *args, code=1)[1]
            assert err == f"gen/{name}: error: the file is out of date: run npkshaderc without --check [EShdCheckMismatch]\n", err
        path.write_bytes(data)
    tool.run("--check", *args)
    tool.file("c/two.npksl", COMPUTE.replace("(1)", "(2)"))
    assert tool.run("--check", *args, code=1)[1].count("out of date") == 4
    return len(before) * 5


def check_messages(tool: Tool) -> None:
    bad = tool.file("m/bad.npksl", "// é\nfn f(x: f32) -> f32 {\n\tlet y = \"\" + nix;\n  return x + 1;\n}\n" + COMPUTE)
    (tool.home / "m/out").mkdir()
    out, err = tool.run("-o", "m/out", bad, "m/none.npksl", tool.file("m/good.npksl", COMPUTE), code=2)
    assert out == "" and err.endswith("m/none.npksl: error: the file cannot be read [EShdImport]\n"), err
    assert re.search(r"^m/bad\.npksl:3:10: error: .* \[EShd\w+\]\n    \tlet y = \"\" \+ nix;\n    \t        \^", err, re.M), err
    assert sorted(tool.files("m/out")) == ["good.spv", "good_refl.npk"], "the file after a broken one is compiled, the broken one is not"

    data = json.loads(tool.run("--diagnostics=json", "-o", "m/out", bad, "m/none.npksl", "m/good.npksl", code=2)[0])
    assert data["ok"] is False and data["files"] == ["m/out/good.spv", "m/out/good_refl.npk"]
    source = (tool.home / "m/bad.npksl").read_bytes()
    human = re.findall(r"^(\S+?):(?:(\d+):(\d+):)? (error|warning): (.*) \[(\w+)\]$", err, re.M)
    rows = [(d["file"], str(d["line"] or ""), str(d["column"] or ""), d["severity"], d["message"], d["code"]) for d in data["diagnostics"]]
    assert rows == human and len(rows) >= 2
    first = data["diagnostics"][0]
    assert source[:first["offset"]].count(b"\n") == first["line"] - 1
    quotes = tool.file("m/\"q\t.npksl", COMPUTE)
    assert json.loads(tool.run("--diagnostics=json", "-o", "m/out", quotes)[0])["files"][0] == "m/out/\"q\t.spv"
    assert json.loads(tool.run("--diagnostics=json", "-o", "m/out", "m/good.npksl")[0])["ok"] is True

    many = tool.file("m/many.npksl", "".join(f"fn f{k}() -> f32 {{ return {k}; }}\n" for k in range(100)) + COMPUTE)
    err = tool.run("-o", "m/out", many, code=1)[1]
    assert err.count(" error: ") == 64 and err.endswith("(more messages follow once these are dealt with)\n")
    assert "larger than 1 MiB" in tool.run(tool.file("m/big.npksl", "// " + "x" * (1 << 20)), code=1)[1]
    assert "the file cannot be read" in tool.run("m/out", code=2)[1]
    assert tool.run("-o", "no/such/dir", "m/good.npksl", code=2)[1].count("the file cannot be written") == 2
    # Standard output that is closed is no reason to trap.
    r = subprocess.run(f'"{tool.binary}" --help >&-', shell=True, capture_output=True, check=False)
    assert r.returncode == 0


def check_documents(tool: Tool) -> int:
    """Every `npksl` block of the documentation compiles without a message. One that begins with the comment
    `// NAME.npksl` is a module for the others of its page; it is compiled if it has an entry point."""
    count = 0
    for page in (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))):
        blocks = re.findall(r"^```npksl\n(.*?)^```$", page.read_text(), re.M | re.S)
        (tool.home / "docs" / page.stem).mkdir(parents=True)
        names = [re.match(r"// ([\w/]+\.npksl)\n", block) for block in blocks]
        files = [tool.file(f"docs/{page.stem}/{m[1] if m else f'block{k}.npksl'}", block) for k, (block, m) in enumerate(zip(blocks, names))]
        for k, (name, block) in enumerate(zip(files, blocks)):
            if not re.search(r"^@(vertex|fragment|compute|gui_fragment)\b", block, re.M):
                assert names[k], f"block {k + 1} of {page.name} has no entry point"
                continue
            gui = ",npk-cpu-simd" if "@gui_fragment" in block else ""
            assert tool.run(ALL + gui, "-o", f"docs/{page.stem}", name) == ("", ""), f"block {k + 1} of {page.name}"
        count += len(blocks)
    return count


def check_example(tool: Tool) -> None:
    """examples/badge/run.sh, as docs/FAILOVER.md says: the picture has the badge's colours where they belong."""
    out = tool.home / "badge"
    r = subprocess.run(["bash", str(ROOT / "examples/badge/run.sh"), str(tool.binary), str(out)], text=True, capture_output=True, check=False)
    assert r.returncode == 0 and r.stdout.strip() == str(out / "badge.ppm"), r.stdout + r.stderr
    data = (out / "badge.ppm").read_bytes()
    assert data.startswith(b"P6\n480 96\n255\n") and len(data) == 14 + 480 * 96 * 3, len(data)

    def pixel(x: int, y: int) -> tuple[int, ...]:
        return tuple(data[14 + (y * 480 + x) * 3:][:3])
    assert pixel(0, 0) == (0, 0, 0) and pixel(400, 48) == (51, 56, 66) and pixel(300, 48)[2] > 200, (pixel(0, 0), pixel(400, 48), pixel(300, 48))


def check_all(binary: Path, home: Path) -> tuple[dict[str, bytes], int, int, int]:
    tool = Tool(binary, home)
    files = check_corpus(tool)
    n_refused = check_options(tool)
    check_imports(tool)
    n_checks = check_check(tool)
    check_messages(tool)
    return files, n_refused, n_checks, check_documents(tool)


def main() -> None:
    assert not sys.argv[1:], __doc__
    with tempfile.TemporaryDirectory(prefix="npkshader-wp19-") as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        work = Path(tmp)
        built = subprocess.run([str(emitter.BUILD_SH), "-o", str(work / "bin"), str(PROG)], text=True, capture_output=True, check=False)
        assert built.returncode == 0, built.stderr
        prefix = built.stdout.strip()
        runs = [pool.submit(check_all, Path(f"{prefix}.{level}"), work / level) for level in ("O0", "O2")]
        (files, n_refused, n_checks, n_docs), other = runs[1].result(), runs[0].result()
        check_example(Tool(Path(f"{prefix}.O2"), work / "example"))
        assert files == other[0], "-O0 and -O2 write different files"
        n_fns = emitter.check_ir(Path(f"{prefix}.ll"), ("npkshaderc_main",), 25)
        size = os.stat(f"{prefix}.O2").st_size
    print(
        f"WP-SHD-19 PASS (PORT-SHD-13, AT-SHD-19): npkshaderc writes {len(files)} files for {len(emitter.CORPUS)} shaders, the driver's and the same at -O0 and -O2, "
        f"{n_refused} wrong command lines refused, imports stay in their roots, --check notices {n_checks} changes, messages mark their place and are JSON on request, "
        f"{n_docs} shaders in the documentation compile and examples/badge draws its picture, {n_fns} IR funcs with 0 floats/indirect/recursion, one static binary of {size // 1024} KiB"
    )


if __name__ == "__main__":
    main()
