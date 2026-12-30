"""Public repository hygiene checks: switch registry, env-var audit, and no stale names/paths."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Stale package names, local absolute home/volume paths, and retired env-var prefixes.
_STALE_PATTERNS = [
    r"/(?:home|Users)/[a-zA-Z0-9._-]+/",
    r"\bvllm[-_]humming\b",
    r"\bvllm[-_]gguf[-_]plugin\b",
    r"\bvllm[-_]ora\b",
    r"\bVLLM_ORA_(?:CACHE|GGUF_CACHE)_DIR\b",
    r"\bhumming\.(?:exact_wire|formats|arch|schema\.gguf)\b",
]
_STALE_RE = re.compile("|".join(_STALE_PATTERNS))

# Non-switch environment variables legitimately read by ora_vllm runtime helpers.
_ALLOWED_DIRECT_ENV_VARS = frozenset(
    {
        "XDG_CACHE_HOME",
        "CUDA_HOME",
        "CUDA_PATH",
        "VLLM_DISABLE_COMPILE_CACHE",
        "ORA_TEST_HEURISTICS_SM",
        "ORA_TEST_HEURISTICS_DEVICE",
    }
)


def test_no_local_paths_or_stale_references() -> None:
    hits: list[str] = []
    self_path = Path(__file__).resolve()
    for sub in (
        "ora_vllm",
        "tests",
        "docs",
        "examples",
        ".agents",
        ".github",
        "AGENTS.md",
        "CLAUDE.md",
        "README.md",
        "NOTICE",
        "pyproject.toml",
    ):
        target = REPO_ROOT / sub
        if not target.exists():
            continue
        files = [target] if target.is_file() else list(target.rglob("*"))
        for p in files:
            if not p.is_file() or p.resolve() == self_path:
                continue
            if p.suffix in (".so", ".pyc", ".o", ".a") or "__pycache__" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for idx, line in enumerate(text.splitlines(), start=1):
                m = _STALE_RE.search(line)
                if m:
                    rel = p.relative_to(REPO_ROOT)
                    hits.append(f"{rel}:{idx}: matched {m.group(0)!r}")
    assert not hits, "Stale references or local paths found:\n" + "\n".join(hits[:30])


_FORWARDED_VLLM_FLAGS = frozenset(
    {
        "--port",
        "--host",
        "--language-model-only",
        "--no-language-model-only",
        "--no-enable-extensible-kv-cache",
        "--enforce-eager",
        "--api-key",
        "--hf-token",
        "--speculative-config",
        "--attention-backend",
        "--kv-cache-dtype",
    }
)


def _format_expected_default(sw: object) -> str:
    val = sw.default  # type: ignore[attr-defined]
    if val is None:
        return "unset"
    if isinstance(val, bool):
        return "1" if val else "0"
    return str(val)


def _parse_markdown_switch_rows(text: str) -> dict[str, tuple[str, str]]:
    """Return ``switch_name -> (default_cell, graph_key_cell)`` from Markdown tables."""
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        if not line.startswith("| `ORA_"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        name = cells[0].strip("`")
        # Public/transport tables have 5 columns (Switch | CLI flag | Default | Graph key | Desc);
        # internal table has 4 columns (Switch | Default | Graph key | Desc).
        if len(cells) == 5:
            default_cell = cells[2].strip("`")
            graph_cell = cells[3]
        elif len(cells) == 4:
            default_cell = cells[1].strip("`")
            graph_cell = cells[2]
        else:
            raise AssertionError(f"Unexpected switch table row format: {line!r}")
        rows[name] = (default_cell, graph_cell)
    return rows


def test_docs_and_cli_sync_with_switch_registry() -> None:
    from ora_vllm.cli import _build_serve_parser
    from ora_vllm.kernels.config import switches

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    env_doc = (REPO_ROOT / "docs" / "environment-variables.md").read_text(encoding="utf-8")
    skill_path = REPO_ROOT / ".agents" / "skills" / "ora-vllm" / "SKILL.md"
    assert skill_path.is_file(), "Missing agent skill .agents/skills/ora-vllm/SKILL.md"
    assert (REPO_ROOT / "AGENTS.md").is_file(), "Missing root AGENTS.md"
    assert (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"

    serve_parser = _build_serve_parser()
    serve_flags: set[str] = set()
    for action in serve_parser._actions:
        serve_flags.update(action.option_strings)

    # 1. Every registered switch appears in docs/environment-variables.md with exact Default & Graph key.
    env_rows = _parse_markdown_switch_rows(env_doc)
    assert set(env_rows) == set(switches.REGISTRY), (
        f"docs/environment-variables.md mismatch vs REGISTRY: "
        f"missing={sorted(set(switches.REGISTRY) - set(env_rows))}, "
        f"extra={sorted(set(env_rows) - set(switches.REGISTRY))}"
    )
    for name, sw in switches.REGISTRY.items():
        got_def, got_gk = env_rows[name]
        assert got_def == _format_expected_default(sw), (
            f"docs/environment-variables.md default for {name}: got {got_def!r}, expected {_format_expected_default(sw)!r}"
        )
        expected_gk = "Yes" if sw.param_set else "No"
        assert got_gk == expected_gk, (
            f"docs/environment-variables.md Graph key for {name}: got {got_gk!r}, expected {expected_gk!r}"
        )

    # 2. Every public switch appears in README.md with exact Default & Graph key.
    readme_rows = _parse_markdown_switch_rows(readme)
    expected_public = {sw.name for sw in switches.switches_by_visibility("public")}
    assert set(readme_rows) == expected_public, (
        f"README.md public switch table mismatch: "
        f"missing={sorted(expected_public - set(readme_rows))}, "
        f"extra={sorted(set(readme_rows) - expected_public)}"
    )
    for name in expected_public:
        sw = switches.REGISTRY[name]
        got_def, got_gk = readme_rows[name]
        assert got_def == _format_expected_default(sw)
        assert got_gk == ("Yes" if sw.param_set else "No")

    # 3. Every Switch.cli_flag is registered on the real `ora-vllm serve` parser.
    missing_cli_flags = [
        (sw.name, sw.cli_flag)
        for sw in switches.REGISTRY.values()
        if sw.cli_flag is not None and sw.cli_flag not in serve_flags
    ]
    assert not missing_cli_flags, f"Switch cli_flag values missing from serve parser: {missing_cli_flags}"

    # 4. Every `--flag` mentioned in SKILL.md (outside `ora-vllm tune` / forwarded vLLM flags)
    #    must be a real `ora-vllm serve` parser option.
    skill = skill_path.read_text(encoding="utf-8")
    tune_only_flags = {"--quick", "--budget"}
    allowed_skill_flags = serve_flags | _FORWARDED_VLLM_FLAGS | tune_only_flags
    unknown_skill_flags = sorted(
        flag
        for flag in set(re.findall(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9-]*", skill))
        if flag not in allowed_skill_flags
    )
    assert not unknown_skill_flags, (
        f"Unrecognized CLI flags referenced in SKILL.md: {unknown_skill_flags}"
    )


def test_all_switch_lookups_registered() -> None:
    from ora_vllm.kernels.config import switches

    pat = re.compile(r'switches\.(?:on|value|choice|opt_int|opt_str)\(\s*["\']([A-Z0-9_]+)["\']')
    missing: list[str] = []
    for p in (REPO_ROOT / "ora_vllm").rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        for m in pat.finditer(text):
            name = m.group(1)
            if name not in switches.REGISTRY:
                missing.append(f"{p.relative_to(REPO_ROOT)}: {name}")
    assert not missing, "Unregistered switch lookups:\n" + "\n".join(missing)


def test_all_os_environ_reads_allowed() -> None:
    from ora_vllm.kernels.config import switches

    lit_pat = re.compile(r'os\.environ(?:\.get)?\(\s*["\']([A-Z0-9_]+)["\']|os\.environ\[\s*["\']([A-Z0-9_]+)["\']\s*\]')
    bad: list[str] = []
    for p in (REPO_ROOT / "ora_vllm").rglob("*.py"):
        if "__pycache__" in p.parts or p.name == "switches.py":
            continue
        text = p.read_text(encoding="utf-8")
        for m in lit_pat.finditer(text):
            name = m.group(1) or m.group(2)
            if name not in _ALLOWED_DIRECT_ENV_VARS and name not in switches.REGISTRY:
                bad.append(f"{p.relative_to(REPO_ROOT)}: {name}")
    assert not bad, "Unregistered direct os.environ accesses:\n" + "\n".join(bad)
