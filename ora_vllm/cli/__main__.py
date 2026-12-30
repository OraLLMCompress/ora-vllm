"""Allow running ``python -m ora_vllm.cli``."""

from __future__ import annotations

from ora_vllm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
