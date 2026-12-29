"""Hardware detection and device / precision selection.

Design notes
------------
* ROCm builds of PyTorch expose AMD GPUs through the ``torch.cuda`` API, so
  "cuda" device strings are correct for both vendors. What differs is feature
  support, so we detect the backend explicitly (``torch.version.hip``) instead
  of assuming CUDA.
* Nothing here imports torch at module import time. The UI can start, and the
  API / ONNX paths can run, on machines without a working torch install.
* Capabilities (bf16, SDPA kernels, bitsandbytes) are probed, never assumed.

The ROCm environment defaults mirror what the Fizgig trainer ships for
Windows ROCm 7.x wheels (MIOpen fast find mode, AOTriton SDPA kernels on RDNA3+,
math-only SDPA on RDNA1/2).
"""
from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import logging
import os
import platform
import threading
from dataclasses import dataclass
from functools import lru_cache

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    id: str               # torch device string: "cuda:0", "cpu", "mps", "xpu:0"
    backend: str          # "rocm" | "cuda" | "mps" | "xpu" | "cpu"
    name: str
    total_memory: int = 0  # bytes (0 = unknown / system RAM)
    arch: str = ""        # e.g. "gfx1100" or "sm_89"
    bf16: bool = False
    integrated: bool | None = None  # torch's is_integrated where it reports one (None = not reported)

    @property
    def is_gpu(self) -> bool:
        return self.backend != "cpu"

    @property
    def label(self) -> str:
        if self.backend == "cpu":
            return "CPU"
        mem = f", {self.total_memory / 2**30:.0f} GB" if self.total_memory else ""
        kind = {"rocm": "ROCm", "cuda": "CUDA", "mps": "Metal", "xpu": "XPU"}.get(self.backend, self.backend)
        return f"{self.name} ({kind}{mem})"


CPU = DeviceInfo(id="cpu", backend="cpu", name=platform.processor() or "CPU", bf16=False)


def torch_installed() -> bool:
    return importlib.util.find_spec("torch") is not None


def _installed_torch_version() -> str:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return ""


def apply_runtime_env() -> None:
    """Set backend environment defaults. Call before torch is first imported.

    Only fills variables the user hasn't set, so launch scripts and power users
    keep full control.
    """
    if "+rocm" in _installed_torch_version().lower():
        os.environ.setdefault("MIOPEN_FIND_MODE", "2")  # FAST: skip exhaustive kernel search on first use
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # flash/mem-efficient SDPA on RDNA3+
        os.environ.pop("ROCBLAS_USE_HIPBLASLT_BATCHED", None)
        _expose_pip_rocm_sdk()
        _select_bitsandbytes_rocm()
    # Reduce fragmentation when models are loaded/unloaded repeatedly.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", ("expandable_segments:True," if expandable_ok() else "")
                          + "garbage_collection_threshold:0.8")
    # Don't phone home to the Hub on every from_pretrained when files are cached.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # onnxruntime (the WD tagger): its Linux builds from 1.29 send a device ID and machine details to Microsoft
    # unless this is set; the Windows builds have their own switch (ort_telemetry_off). Child processes inherit it.
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


# AMD's datacenter cards (Instinct MI100 / MI200 / MI300 / MI350)
_DATACENTER = ("gfx908", "gfx90a", "gfx94", "gfx95")


def _kfd_archs(nodes: str = "/sys/class/kfd/kfd/topology/nodes") -> list[str]:
    """The AMD GPUs' gfx names from the Linux kernel driver ([] elsewhere)."""
    out = []
    try:
        names = sorted(os.listdir(nodes))
    except OSError:
        return out
    for name in names:
        try:
            with open(os.path.join(nodes, name, "properties"), encoding="utf-8") as f:
                version = next((int(ln.split()[1]) for ln in f if ln.startswith("gfx_target_version")), 0)
        except (OSError, ValueError, IndexError):
            continue
        if version:                                  # 0: a CPU node
            out.append(f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}")
    return out


def expandable_ok(archs: list[str] | None = None) -> bool:
    """Whether PyTorch's expandable memory segments may be on. Not on consumer Radeon cards: with them a live tensor
    read back as zeros and a weight turned into NaN on an RX 9070 XT (an upstream report; PyTorch issue 204212). A card
    that cannot be named counts as one. The rule and the report are from Fizgig's utils/rocm_alloc.py (Apache-2.0)."""
    if os.environ.get("TAGSCRIBER_NO_EXPANDABLE") == "1":
        return False
    if "+rocm" not in _installed_torch_version().lower():
        return True
    archs = _kfd_archs() if archs is None else archs
    return bool(archs) and all(a.startswith(_DATACENTER) for a in archs)


def ort_telemetry_off() -> None:
    """Turn off onnxruntime's telemetry events (the Windows builds' switch). Call before a session is created."""
    try:
        import onnxruntime
        onnxruntime.disable_telemetry_events()
    except Exception:  # noqa: BLE001 - no onnxruntime, or a build without the switch: nothing to turn off
        pass


def _expose_pip_rocm_sdk() -> None:
    """Point ROCM_PATH/HIP_PATH at the pip-installed ROCm SDK (TheRock wheels).

    bitsandbytes and a few other libraries locate HIP through these variables
    or by running ``hipinfo``; the wheel layout isn't on PATH by default.
    """
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is None or not spec.submodule_search_locations:
        return
    from pathlib import Path
    core = Path(list(spec.submodule_search_locations)[0])
    os.environ.setdefault("ROCM_PATH", str(core))
    os.environ.setdefault("HIP_PATH", os.environ["ROCM_PATH"])
    import sys
    extra = [core / "bin", Path(sys.executable).parent]      # hipinfo also lives beside the venv's python
    devel = importlib.util.find_spec("_rocm_sdk_devel")
    if devel is not None and devel.submodule_search_locations:
        extra.append(Path(list(devel.submodule_search_locations)[0]) / "bin")
    current = os.environ.get("PATH", "")
    prepend = [str(p) for p in extra if p.is_dir() and str(p) not in current]
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend + [current])


def _select_bitsandbytes_rocm() -> None:
    """Tell bitsandbytes which ROCm build of its library to load: BNB_ROCM_VERSION must match the ROCm bundled with
    the PyTorch wheel (715 for +rocm7.15). Set only when bitsandbytes actually ships that library; otherwise it is
    left unset and bitsandbytes picks for itself. Must run before bitsandbytes is imported."""
    if "BNB_ROCM_VERSION" in os.environ:
        return
    import re
    from pathlib import Path
    m = re.search(r"\+rocm(\d+)\.(\d+)", _installed_torch_version().lower())
    spec = importlib.util.find_spec("bitsandbytes")
    if not m or spec is None or not spec.submodule_search_locations:
        return
    tag = f"{m.group(1)}{m.group(2)}"
    pkg = Path(list(spec.submodule_search_locations)[0])
    if any(pkg.glob(f"libbitsandbytes_rocm{tag}.*")):
        os.environ["BNB_ROCM_VERSION"] = tag


# torch's first import is not thread-safe (concurrent imports can corrupt its op
# registry), and several background tasks may want it at startup.
_torch_lock = threading.RLock()


def _torch():
    with _torch_lock:
        import torch  # noqa: PLC0415 - deliberate lazy import
    return torch


def is_rocm() -> bool:
    if not torch_installed():
        return False
    try:
        torch = _torch()
    except Exception:
        return False
    return bool(getattr(torch.version, "hip", None) or getattr(torch.version, "rocm", None)
                or "+rocm" in torch.__version__.lower())


@lru_cache(maxsize=1)
def detect_devices() -> tuple[DeviceInfo, ...]:
    """All usable compute devices, best first; CPU is always last."""
    with _torch_lock:  # serialize first-time detection across threads
        return _detect_devices()


# ---- which GPU to use ---------------------------------------------------------------------------------------
# A PC with a Ryzen APU plus a discrete Radeon can list the iGPU as device 0. TagScribeR's own rule: skip integrated
# GPUs when a discrete one exists, then take the most memory; ties keep the lowest index. A GPU is integrated when
# torch says so (is_integrated), or when its name / gfx target is a known APU one (torch's flag is not always set
# on ROCm builds). A user-set *_VISIBLE_DEVICES means the user already chose: nothing is overridden.
_VISIBLE_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# APU gfx targets: Raven/Picasso/Renoir (90c), Van Gogh, Rembrandt, Raphael/Granite Ridge, Phoenix/Hawk Point,
# Strix Point/Halo/Krackan. Discrete targets (gfx1100-1102, 1030-1032, 1034) are not listed.
_APU_ARCHS = ("gfx902", "gfx90c", "gfx1033", "gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151",
              "gfx1152", "gfx1153")


def _looks_integrated(name: str, arch: str = "") -> bool:
    import re
    if (arch or "").split(":")[0].lower() in _APU_ARCHS:
        return True
    n = re.sub(r"\(tm\)|\(r\)|[™®]", "", (name or "").lower())
    n = re.sub(r"\s+", " ", n).strip()
    if re.fullmatch(r"(amd )?radeon graphics", n):                      # "AMD Radeon(TM) Graphics"
        return True
    if "rx" in n.split() or "pro" in n.split():
        return False
    if re.search(r"\bvega ?(3|6|7|8|9|10|11)\b", n):                    # Ryzen APU Vega 3..11 (not RX Vega 56/64)
        return True
    return bool(re.search(r"\bradeon (graphics )?\d{3}m\b", n))        # "Radeon 780M Graphics"


def is_integrated_gpu(dev: DeviceInfo) -> bool:
    return dev.integrated is True or _looks_integrated(dev.name, dev.arch)


def _gpu_index(dev: DeviceInfo) -> int:
    try:
        return int(dev.id.split(":")[1])
    except (IndexError, ValueError):
        return 0


def pick_device(devices, environ=None) -> tuple[int, str]:
    """(torch device index, reason) of the GPU to use. Pure: devices are DeviceInfo-like objects (id, backend, name,
    total_memory, arch, integrated); CPU / non-CUDA entries are ignored. Index 0 when nothing says otherwise."""
    environ = os.environ if environ is None else environ
    gpus = [d for d in devices if d.backend in ("rocm", "cuda")]
    if not gpus:
        return 0, "no CUDA/ROCm GPU"
    if len(gpus) == 1:
        return _gpu_index(gpus[0]), "only GPU"
    if any(environ.get(v) not in (None, "") for v in _VISIBLE_VARS):
        return _gpu_index(gpus[0]), "device selection set by the user in the environment; left as is"
    discrete = [d for d in gpus if not is_integrated_gpu(d)]
    if len(discrete) == len(gpus):
        if gpus[0].backend == "cuda":      # NVIDIA, nothing integrated: unchanged (torch's own order)
            return _gpu_index(gpus[0]), "no integrated GPU; torch's default device"
        reason = "most memory of the discrete GPUs"
    elif discrete:
        reason = "discrete GPU with the most memory; integrated graphics skipped"
    else:
        discrete, reason = gpus, "only integrated GPUs; most memory"
    best = max(discrete, key=lambda d: (d.total_memory, -_gpu_index(d)))
    return _gpu_index(best), reason


def best_device_index(devices=None, environ=None) -> int:
    """Torch index of the GPU TagScribeR should use (see pick_device); 0 on a CPU-only machine."""
    return pick_device(detect_devices() if devices is None else devices, environ)[0]


def _best_first(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    """GPUs reordered so the chosen one is first (ids keep torch's indices), and the choice logged."""
    idx, why = pick_device(devices)
    chosen = next((d for d in devices if _gpu_index(d) == idx), devices[0])
    if len(devices) > 1:
        log.info("GPU selection: %s (%s), %s", chosen.name, chosen.id, why)
    return [chosen] + [d for d in devices if d is not chosen]


def pinned_device_env(devices=None, environ=None) -> dict[str, str]:
    """Environment entries for a child process so its device 0 is the chosen GPU: HIP_VISIBLE_DEVICES on ROCm,
    CUDA_VISIBLE_DEVICES on CUDA. Empty when the chosen GPU is already device 0, there is no GPU, or the user set
    one of the *_VISIBLE_DEVICES variables. Indices are torch's, so the parent must not have remapped them."""
    environ = os.environ if environ is None else environ
    devices = detect_devices() if devices is None else devices
    gpus = [d for d in devices if d.backend in ("rocm", "cuda")]
    if not gpus or any(environ.get(v) not in (None, "") for v in _VISIBLE_VARS):
        return {}
    idx = pick_device(devices, environ)[0]
    if idx == 0:
        return {}
    return {("HIP_VISIBLE_DEVICES" if gpus[0].backend == "rocm" else "CUDA_VISIBLE_DEVICES"): str(idx)}


def device_choice_message(devices=None, environ=None) -> str:
    """One line for the console: which GPU is used and why."""
    devices = detect_devices() if devices is None else devices
    idx, why = pick_device(devices, environ)
    d = next((x for x in devices if x.backend in ("rocm", "cuda") and _gpu_index(x) == idx), None)
    return f"GPU: {d.label} [device {idx}] - {why}" if d else "GPU: none (CPU)"


def _detect_devices() -> tuple[DeviceInfo, ...]:
    devices: list[DeviceInfo] = []
    if torch_installed():
        try:
            torch = _torch()
            if torch.cuda.is_available():
                backend = "rocm" if is_rocm() else "cuda"
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    if backend == "rocm":
                        arch = (getattr(props, "gcnArchName", "") or "").split(":")[0]
                    else:
                        arch = f"sm_{props.major}{props.minor}"
                    try:
                        with torch.cuda.device(i):
                            bf16 = bool(torch.cuda.is_bf16_supported())
                    except Exception:
                        bf16 = False
                    integ = getattr(props, "is_integrated", None)
                    devices.append(DeviceInfo(id=f"cuda:{i}", backend=backend, name=props.name,
                                              total_memory=int(props.total_memory), arch=arch, bf16=bf16,
                                              integrated=None if integ is None else bool(integ)))
                devices = _best_first(devices)
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                devices.append(DeviceInfo(id="mps", backend="mps", name="Apple GPU", bf16=False))
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                for i in range(torch.xpu.device_count()):
                    devices.append(DeviceInfo(id=f"xpu:{i}", backend="xpu",
                                              name=torch.xpu.get_device_name(i), bf16=True))
        except Exception as e:  # a broken driver must not take the app down
            log.warning("GPU detection failed, using CPU: %s", e, exc_info=True)
    devices.append(CPU)
    return tuple(devices)


def resolve_device(preference: str = "auto") -> DeviceInfo:
    devices = detect_devices()
    if preference and preference != "auto":
        for d in devices:
            if d.id == preference or (preference == "cuda" and d.id == "cuda:0"):
                return d
        log.warning("Requested device %r not available; falling back to auto.", preference)
    return devices[0]


def resolve_dtype(device: DeviceInfo, preference: str = "auto"):
    """Pick a torch dtype. 'auto' = bf16 where supported, else fp16 on GPU, fp32 on CPU.

    bf16 is preferred over fp16 because several modern VLMs (Qwen2.5/3-VL in
    particular) overflow in fp16 and produce garbage or NaNs.
    """
    torch = _torch()
    table = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if preference in table:
        if preference == "bfloat16" and device.is_gpu and not device.bf16:
            log.warning("%s does not support bfloat16; using float16.", device.name)
            return torch.float16
        if device.backend == "cpu" and preference == "float16":
            log.warning("float16 is very slow / unsupported on CPU; using float32.")
            return torch.float32
        return table[preference]
    if device.backend == "cpu":
        return torch.float32
    return torch.bfloat16 if device.bf16 else torch.float16


def configure_torch_backends(device: DeviceInfo) -> None:
    """Per-device runtime tweaks applied once a device has been chosen."""
    if device.backend not in ("rocm", "cuda"):
        return
    torch = _torch()
    if device.backend == "rocm" and device.arch.startswith(("gfx101", "gfx103")):
        # RDNA1/2 lack the AOTriton flash / mem-efficient kernels; force math SDPA.
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception as e:
            log.debug("Could not adjust SDPA backends: %s", e)
    if device.backend == "cuda":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass


def memory_info(device: DeviceInfo) -> tuple[int, int] | None:
    """(free, total) bytes for a GPU, or None if unknown."""
    if device.backend not in ("rocm", "cuda"):
        return None
    try:
        torch = _torch()
        idx = int(device.id.split(":")[1]) if ":" in device.id else 0
        free, total = torch.cuda.mem_get_info(idx)
        return int(free), int(total)
    except Exception:
        return None


def free_memory() -> None:
    """Release cached allocator memory after unloading a model."""
    import sys
    gc.collect()
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            return  # torch never loaded: nothing to free
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if not is_rocm():
                torch.cuda.ipc_collect()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception as e:
        log.debug("free_memory: %s", e)


def optional_feature(module: str) -> bool:
    """True if an optional acceleration package is importable (no import side effects)."""
    return importlib.util.find_spec(module) is not None


def describe_environment() -> str:
    lines = [f"Python {platform.python_version()} on {platform.system()} {platform.release()}"]
    tv = _installed_torch_version()
    if not tv:
        lines.append("PyTorch: not installed (local models unavailable; API and tagger still work)")
    else:
        lines.append(f"PyTorch: {tv}")
        for d in detect_devices():
            extra = f", arch {d.arch}" if d.arch else ""
            bf = ", bf16" if d.bf16 else ""
            lines.append(f"  - {d.label}{extra}{bf}")
    for mod, label in (("transformers", "Transformers"), ("onnxruntime", "ONNX Runtime"),
                       ("bitsandbytes", "bitsandbytes"), ("flash_attn", "FlashAttention")):
        try:
            v = importlib.metadata.version(mod.replace("_", "-"))
            lines.append(f"{label}: {v}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{label}: not installed")
    try:
        import onnxruntime as ort
        lines.append("ONNX providers: " + ", ".join(ort.get_available_providers()))
    except Exception:
        pass
    return "\n".join(lines)
