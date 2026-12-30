"""Enforce strict zero-vllm-import boundary on ``ora_vllm.kernels`` and CUDA header paths."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kernels_package_never_imports_vllm() -> None:
    """Import every module under ``ora_vllm.kernels`` in a fresh subprocess with ``vllm`` blocked."""
    code = """
import importlib, pkgutil, sys

class _BlockVllmFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            raise AssertionError(f"ora_vllm.kernels must never import {fullname!r}")
        return None

sys.meta_path.insert(0, _BlockVllmFinder())
pkg = importlib.import_module("ora_vllm.kernels")
count = 0
for mod in pkgutil.walk_packages(pkg.__path__, prefix="ora_vllm.kernels."):
    importlib.import_module(mod.name)
    count += 1
assert count >= 15, f"Expected >= 15 kernel modules walked, got {count}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Kernel vllm-boundary check failed:\n{proc.stdout}\n{proc.stderr}"


def test_exact_wire_csrc_dir_contains_headers() -> None:
    from ora_vllm.kernels.exact_wire.kernels import CSRC_DIR

    assert (CSRC_DIR / "common.cuh").is_file(), f"Missing common.cuh under {CSRC_DIR}"
    assert (CSRC_DIR / "p1_engine.cuh").is_file(), f"Missing p1_engine.cuh under {CSRC_DIR}"
    assert (CSRC_DIR / "dense_engine.cuh").is_file(), f"Missing dense_engine.cuh under {CSRC_DIR}"
