"""Shaders on a real Vulkan device: Mesa's lavapipe, on the CPU, through npkvulkan, with Khronos' validation layer listening.

A job is a shader and what is bound to it; the answer is what it has written. tests/gpu/gpu.npk does them all in one run. Where npkvulkan, lavapipe or the layer are missing, whoever asks is told by `missing()`, and so is a shell that runs this file."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
VULKAN = Path(os.environ.get("NPKVULKAN_HOME") or ROOT.parent / "npkvulkan")
CACHE = Path.home() / ".cache/npkshader"
UNIFORM, STORAGE, SAMPLED, STORAGE_IMAGE, SAMPLER = 1, 2, 3, 4, 6            # as npkvulkan's wire_opcodes.npk has them
RGBA8, BGRA8, RGBA16F, R32UI, R32F, RG32F, RGB32F, RGBA32F = 37, 44, 97, 98, 100, 103, 106, 109           # VkFormat
PIXEL = {RGBA8: 4, BGRA8: 4, RGBA16F: 8, R32UI: 4, R32F: 4, RGBA32F: 16}
VERTEX, FRAGMENT = 1, 16                                                     # shader stages
OVER, TWO_COLORS = 1, 2                                                      # ways to blend


def lavapipe() -> str:
    for folder in "/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d":
        for path in sorted(Path(folder).glob("lvp_icd*.json")):
            return str(path)
    return ""


def layers() -> str:
    for folder in Path.home() / ".cache/npkvulkan/layer", Path("/usr/share/vulkan/explicit_layer.d"):
        if (folder / "VkLayer_khronos_validation.json").exists():
            return str(folder)
    return ""


def missing() -> str:
    """What isn't there of all that is needed, or an empty text"""
    if not (VULKAN / "src/api/npkvulkan_api.npk").exists():
        return "npkvulkan beside this repository"
    if not (VULKAN.parent / "nitpick/lib/nbridge.npk").exists():
        return "nitpick beside npkvulkan"
    return "" if lavapipe() and layers() else "lavapipe or the validation layer (mesa-vulkan-drivers, vulkan-validationlayers)"


def built(program: Path) -> Path:
    """A program at -O2, kept until a source of it changes. The suites that use it share it"""
    total = hashlib.sha256(program.read_bytes() + (ROOT / "nitpick.toml").read_bytes())
    for folder in ROOT / "src", VULKAN / "src":
        for path in sorted(folder.rglob("*.npk")):
            total.update(path.read_bytes())
    home = CACHE / f"built/{program.stem}-{total.hexdigest()[:20]}"
    if not home.is_dir():
        home.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=home.parent) as folder:
            done = subprocess.run([ROOT / "scripts/build.sh", "-o", Path(folder) / "out", program], capture_output=True, text=True)
            assert done.returncode == 0, (done.stdout + done.stderr)[-2000:]
            for old in home.parent.glob(f"{program.stem}-*"):
                shutil.rmtree(old, ignore_errors=True)
            try:
                (Path(folder) / "out").rename(home)
            except OSError:         # another suite was faster
                pass
    return home / f"{program.stem}.O2"


def driver() -> Path:
    done = subprocess.run([VULKAN / "scripts/build_driver.sh"], stdout=subprocess.PIPE, text=True, env=os.environ | {"NPKVULKAN_BUILD_DIR": str(CACHE / "driver")})
    assert done.returncode == 0, "npkvulkan's driver does not build"
    return Path(done.stdout.split()[-1])


def compile(sources: dict[str, str], *options: str) -> dict[str, bytes]:
    """The files that npkshaderc makes of shaders, by their names. A shader's own descriptors go to set 2, where npkvulkan has what is pushed, and its entry point is called `main`"""
    tool = built(ROOT / "src/api_cli/npkshaderc_main.npk")
    with tempfile.TemporaryDirectory() as folder:
        for name, text in sources.items():
            if "@gui_fragment" not in text:
                text = re.sub(r"(@(?:compute|vertex|fragment)[^{]*?\bfn )\w+", r"\1main", text.replace("@group(0)", "@group(2)"), flags=re.S)
            (Path(folder) / f"{name}.npksl").write_text(text)
        done = subprocess.run([tool, "-o", folder, *(options or ("--target=spirv16",)), *(f"{name}.npksl" for name in sources)], cwd=folder, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.suffix != ".npksl"}


def pack(*all) -> bytes:
    """Numbers of 8 bytes, bytes with their length in front, and lists with their number of elements"""
    out = b""
    for v in all:
        if isinstance(v, bytes):
            out += struct.pack("<q", len(v)) + v
        elif isinstance(v, list):
            out += struct.pack("<q", len(v)) + b"".join(pack(*one) for one in v)
        else:
            out += struct.pack("<q", int(v))
    return out


@dataclass
class Bound:
    """Something that a shader has at a binding"""
    binding: int
    type: int
    data: bytes = b""
    format: int = 0             # of an image; of a sampler whether it is linear. Beyond its edges, an image goes on with them
    size: tuple[int, int] = (0, 0)
    levels: int = 1             # each half as large as the one before, one after the other in `data`

    def packed(self) -> tuple:
        return self.binding, self.type, self.format, *self.size, self.levels, self.data


@dataclass
class Compute:
    shader: bytes
    bound: list[Bound]
    groups: tuple[int, int, int] = (1, 1, 1)
    push: bytes = b""

    def packed(self) -> bytes:
        return pack(0, pack(self.shader, self.push, *self.groups, [b.packed() for b in self.bound]))


@dataclass
class Draw:
    vertex: bytes
    fragment: bytes
    size: tuple[int, int]
    bound: list[Bound] = field(default_factory=list)
    push: bytes = b""
    push_stages: int = 0
    block: bytes = b""          # set 0, binding 0
    format: int = BGRA8
    blend: int = 0
    depth: bool = False
    vertices: int = 3
    instances: int = 1
    strip: bool = False
    buffers: list[tuple[int, bool, bytes]] = field(default_factory=list)                    # bytes of each, whether for an instance, and all of them
    attributes: list[tuple[int, int, int, int]] = field(default_factory=list)               # location, which buffer, format, offset

    def packed(self) -> bytes:
        return pack(1, pack(self.vertex, self.fragment, self.push, self.push_stages, self.block, *self.size, self.format, self.blend, self.depth, self.vertices, self.instances, self.strip, self.buffers, self.attributes,
                            [b.packed() for b in self.bound]))


CODES = {0: "", 1: "bad use", 2: "a pipeline that can't be", 3: "not here", 4: "failed", 5: "out of memory", 6: "device lost", 7: "context lost", 9: "something else"}


def run(jobs: list[Compute | Draw]) -> list[dict[int, bytes]]:
    """What is in each job's storage buffers and images afterwards, by their bindings, and at -1 the picture of a Draw. The validation layer has to be silent"""
    env = os.environ | {"VK_DRIVER_FILES": lavapipe(), "LP_NUM_THREADS": "2", "VK_LOADER_LAYERS_DISABLE": "~implicit~", "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation", "VK_LAYER_PATH": layers()}
    with tempfile.NamedTemporaryFile() as file:
        for job in jobs:
            file.write(job.packed())
        file.flush()
        done = subprocess.run([built(ROOT / "tests/gpu/gpu.npk"), driver(), file.name], capture_output=True, env=env, timeout=600)
    said = done.stderr.decode(errors="replace")[-1500:]
    assert done.returncode == 0, f"exit code {done.returncode} {said}"
    answers, at = [], 0
    while at < len(done.stdout):
        code, size = struct.unpack_from("<2q", done.stdout, at)
        answers.append((code, done.stdout[at + 16:at + 16 + size]))
        at += 16 + size
    quiet, words = answers.pop()
    said += words.decode(errors="replace")
    assert quiet == 1000, f"the validation layer has {(quiet - 1000) // 1000} errors and {quiet % 1000} warnings: {said[-3000:]}"
    wrong = [(i, CODES.get(code, code)) for i, (code, _) in enumerate(answers) if code]
    assert not wrong and len(answers) == len(jobs), (wrong, said)
    out = []
    for job, (_, data) in zip(jobs, answers):
        parts, at = {}, 0
        for b in job.bound:
            if b.type in (STORAGE, STORAGE_IMAGE):
                parts[b.binding] = data[at:at + len(b.data)]
                at += len(b.data)
        if isinstance(job, Draw):
            parts[-1] = data[at:]
        assert isinstance(job, Draw) or at == len(data)
        out.append(parts)
    return out


if __name__ == "__main__":
    print(missing())
