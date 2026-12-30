"""Optional test/override hooks for target SM version (off in production)."""

from __future__ import annotations

import os

ENV_SM = "ORA_TEST_HEURISTICS_SM"
ENV_DEVICE = "ORA_TEST_HEURISTICS_DEVICE"


def sm_override() -> int | None:
    raw = os.environ.get(ENV_SM, "").strip()
    return int(raw) if raw else None


def device_override() -> str | None:
    raw = os.environ.get(ENV_DEVICE, "").strip()
    return raw or None
