"""JIT builder and loader for the standalone ``libora_vllm_launcher.so`` C++ extension."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.cpp_extension import include_paths

_LAUNCHER_DIR = Path(__file__).resolve().parent
_SOURCES = ("launcher_main.cpp", "exact_wire.h", "mapped_file.h", "torch_api.h", "utils.h")
_INIT_LOCK = threading.Lock()
_LOADED = False


def _source_digest() -> str:
    h = hashlib.sha256()
    h.update(torch.__version__.encode("utf-8"))
    for name in _SOURCES:
        h.update(name.encode("utf-8"))
        h.update((_LAUNCHER_DIR / name).read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    from ora_vllm.kernels.config import switches

    return switches.cache_root() / "launcher"


def _find_cuda_include() -> Path:
    candidates = []
    for env in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env)
        if val:
            candidates.append(Path(val) / "include")
    try:
        import nvidia.cuda_runtime as cr  # type: ignore[import-not-found]
        for p in cr.__path__:
            candidates.append(Path(p) / "include")
    except Exception:
        pass
    try:
        import site
        for sp in site.getsitepackages():
            for rel in ("nvidia/cu13/include", "nvidia/cuda_runtime/include"):
                candidates.append(Path(sp) / rel)
    except Exception:
        pass
    candidates.append(Path("/usr/local/cuda/include"))
    for cand in candidates:
        if (cand / "cuda.h").is_file():
            return cand
    raise FileNotFoundError("Could not locate cuda.h to compile libora_vllm_launcher.so")


def _find_libcuda_dir(tmp_dir: Path) -> Path:
    for cand in (
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/usr/local/cuda/lib64/stubs"),
    ):
        if (cand / "libcuda.so").exists() or (cand / "libcuda.so.1").exists():
            if (cand / "libcuda.so").exists():
                return cand
    # Build a tiny link-time stub matching SONAME libcuda.so.1 (same pattern as upstream humming)
    stub_c = tmp_dir / "cuda_stub.c"
    stub_so = tmp_dir / "libcuda.so"
    if not stub_so.exists():
        stub_c.write_text("void ora_vllm_cuda_stub(void) {}\n", encoding="utf-8")
        subprocess.run(
            ["cc", "-shared", str(stub_c), "-Wl,-soname,libcuda.so.1", "-o", str(stub_so)],
            check=True,
        )
    return tmp_dir


def build_or_get_launcher_so() -> Path:
    """Compile (if not cached) and return the path to ``libora_vllm_launcher.so``."""
    digest = _source_digest()
    out_dir = _cache_dir() / digest
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "libora_vllm_launcher.so"
    if so_path.is_file():
        return so_path

    lock = FileLock(str(out_dir / ".build.lock"))
    with lock:
        if so_path.is_file():
            return so_path
        compiler = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if compiler is None:
            raise RuntimeError("No C++ compiler (g++/c++/clang++) found to build libora_vllm_launcher.so")
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        cuda_inc = _find_cuda_include()
        cuda_lib = _find_libcuda_dir(out_dir)
        tmp_so = out_dir / f".libora_vllm_launcher.{os.getpid()}.so"
        cmd = [
            compiler,
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-shared",
            str(_LAUNCHER_DIR / "launcher_main.cpp"),
            "-o",
            str(tmp_so),
            *[f"-I{p}" for p in include_paths()],
            f"-I{cuda_inc}",
            f"-L{cuda_lib}",
            f"-L{torch_lib}",
            "-lcuda",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-lc10",
            "-lc10_cuda",
            f"-Wl,-rpath,{torch_lib}",
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
        return so_path


def init_ora_launcher() -> None:
    """Ensure ``libora_vllm_launcher.so`` and upstream ``humming`` launcher are loaded."""
    global _LOADED
    if _LOADED:
        return
    with _INIT_LOCK:
        if _LOADED:
            return
        # Ensure upstream humming launcher is initialized before any ws_i8 dispatcher call.
        from humming.ops.launcher import init_humming_launcher

        init_humming_launcher()
        so_path = build_or_get_launcher_so()
        torch.ops.load_library(str(so_path))
        _LOADED = True
