"""CPU tests for safetensors shard paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from ora_vllm.plugin.safetensors_io import _is_within_base_scope


@pytest.mark.parametrize(
    ("target", "allowed"),
    [
        ("hub/models--org--name/blobs/digest", True),
        ("hub/blobs/di/digest", True),
        ("hub/models--org--other/blobs/digest", False),
        ("outside/digest", False),
    ],
)
def test_hf_snapshot_links_stay_within_blob_stores(tmp_path: Path, target: str, allowed: bool) -> None:
    snapshot = tmp_path / "hub/models--org--name/snapshots/revision"
    snapshot.mkdir(parents=True)
    blob = tmp_path / target
    blob.parent.mkdir(parents=True)
    blob.touch()
    link = snapshot / "tokenizer.json"
    link.symlink_to(blob)
    assert _is_within_base_scope(link, snapshot) is allowed
