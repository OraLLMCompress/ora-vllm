"""vLLM ``WeightsMapper`` forward/inverse prefix mapping, exclusions, and model-ref matching."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def normalize_mappers(hf_to_vllm_mapper: Any | None) -> tuple[Any, ...]:
    """Normalize None, one WeightsMapper, or a sequence of mappers into an ordered tuple."""
    if hf_to_vllm_mapper is None:
        return ()
    if isinstance(hf_to_vllm_mapper, (list, tuple)):
        out: list[Any] = []
        for item in hf_to_vllm_mapper:
            if item is not None:
                out.extend(normalize_mappers(item))
        return tuple(out)
    return (hf_to_vllm_mapper,)


def _rename_map_fn(mapper: Any) -> Any:
    rm = mapper.get_rename_mapper() if hasattr(mapper, "get_rename_mapper") else mapper
    return getattr(rm, "map_name", None) or getattr(rm, "_map_name", None)


def map_prefix_with_mapper(prefix: str, mapper: Any) -> str | None:
    """Forward-map one module prefix through a vLLM quantization rename ``WeightsMapper``."""
    map_fn = _rename_map_fn(mapper)
    if not callable(map_fn):
        return prefix
    mapped = map_fn(f"{prefix}.weight")
    if mapped is None:
        return None
    if mapped.endswith(".weight"):
        return mapped[: -len(".weight")]
    return mapped


def effective_exclusions(cfg: Any) -> tuple[str, ...] | None:
    """Collect runtime exclusions from ``exclude_modules`` and any attached ``ignored_layers``.

    Returns ``None`` when ``exclude_modules`` is ``None`` (absent override, allowing fallback to
    ``full_config``) and ``()`` when explicitly cleared to an empty sequence.
    """
    raw_excl = getattr(cfg, "exclude_modules", None)
    ext_ignored = getattr(cfg, "ignored_layers", None)
    if raw_excl is None and not isinstance(ext_ignored, (list, tuple)):
        return None
    out: list[str] = []
    if isinstance(raw_excl, (list, tuple)):
        out.extend(str(x) for x in raw_excl)
    if isinstance(ext_ignored, (list, tuple)):
        out.extend(str(x) for x in ext_ignored)
    return tuple(out)


def active_mappers(cfg: Any) -> tuple[Any, ...]:
    """Return the ordered sequence of vLLM rename mappers attached to ``cfg``."""
    mappers = getattr(cfg, "_vllm_mappers", None)
    if mappers:
        return tuple(mappers)
    mapper = getattr(cfg, "hf_to_vllm_mapper", None)
    if mapper is not None:
        return (mapper,)
    return ()


def forward_map_quantized_layers(
    quantized_layers: Mapping[str, Any], mapper: Any
) -> dict[str, Any]:
    """Forward-map ``quantized_layers`` keys through ``mapper``, rejecting conflicting collisions."""
    out: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for raw_key, entry in quantized_layers.items():
        mapped = map_prefix_with_mapper(raw_key, mapper)
        if mapped is None:
            continue
        if mapped in out and out[mapped] != entry:
            raise ValueError(
                f"Conflicting quantized_layers mapping to {mapped!r} from "
                f"{sources[mapped]!r} ({out[mapped]!r}) and {raw_key!r} ({entry!r})"
            )
        out[mapped] = entry
        sources[mapped] = raw_key
    return out


def forward_map_exclusions(exclusions: Sequence[str], mapper: Any) -> list[str]:
    """Forward-map exclusion patterns through ``mapper`` while preserving regex and glob semantics."""
    map_fn = _rename_map_fn(mapper)
    if not callable(map_fn):
        return list(exclusions)
    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    for pat in exclusions:
        if pat.startswith("re:"):
            _add(pat)
            continue
        if any(ch in pat for ch in "*?["):
            # Map the literal prefix before the first wildcard when possible, keeping the
            # wildcard suffix verbatim so patterns like `q_proj*` continue to match `q_proj_extra`.
            mapped_direct = map_prefix_with_mapper(pat, mapper)
            if mapped_direct is not None and any(ch in mapped_direct for ch in "*?["):
                _add(mapped_direct)
            else:
                _add(pat)
            continue
        mapped_direct = map_prefix_with_mapper(pat, mapper)
        if mapped_direct is not None:
            _add(mapped_direct)
    return out


def prefix_variants(prefix: str, hf_to_vllm_mapper: Any | None = None) -> list[str]:
    """Generate candidate checkpoint prefix spellings matching HF and vLLM module wrappers."""
    cands: list[str] = []

    def _add(p: str) -> None:
        if p and p not in cands:
            cands.append(p)

    def _expand_wrapper_aliases() -> None:
        for base in list(cands):
            if base.startswith("draft_model."):
                _add(base[len("draft_model.") :])
        for base in list(cands):
            for src, dst in (
                ("language_model.model.", "model.language_model."),
                ("language_model.model.", "model."),
                ("model.language_model.", "model."),
                ("model.language_model.", "language_model.model."),
                ("model.", "model.language_model."),
                ("model.", "language_model.model."),
                ("language_model.", "model.language_model."),
                ("language_model.", ""),
                ("model.mtp.", "mtp."),
                ("mtp.", "model.mtp."),
            ):
                if base.startswith(src):
                    _add(dst + base[len(src) :])
            if not base.startswith("model."):
                _add("model." + base)
                _add("model.language_model." + base)
            if base.startswith("model."):
                _add(base[len("model.") :])
            if base.startswith("model.language_model."):
                _add(base[len("model.language_model.") :])
            if base.startswith("language_model.model."):
                _add(base[len("language_model.model.") :])

    def _literal_regex_source(pat: Any) -> tuple[bool, bool, str] | None:
        if not isinstance(pat, str):
            flags = getattr(pat, "flags", None)
            mod = type(pat).__module__
            if mod == "re":
                allowed_flags = (0, int(re.UNICODE))
            elif mod in ("_regex", "regex") or mod.startswith("regex."):
                try:
                    import regex as _regex_mod

                    v0 = int(getattr(_regex_mod, "VERSION0", 0))
                    u = int(getattr(_regex_mod, "UNICODE", 0))
                    allowed_flags = (0, u, v0, v0 | u)
                except ImportError:
                    return None
            else:
                return None
            if not isinstance(flags, int) or flags not in allowed_flags:
                return None
            pat = getattr(pat, "pattern", None)
            if not isinstance(pat, str):
                return None
        anchored = pat.startswith("^")
        body = pat[1:] if anchored else pat
        boundary = False
        for suffix in (r"(?=\.|$)", r"(?=$|\.)"):
            if body.endswith(suffix):
                body = body[: -len(suffix)]
                boundary = True
                break
        if body.endswith("$"):
            return None
        chars: list[str] = []
        i = 0
        while i < len(body):
            ch = body[i]
            if ch == "\\":
                if i + 1 >= len(body):
                    return None
                nxt = body[i + 1]
                if nxt.isalnum():
                    return None
                chars.append(nxt)
                i += 2
            elif ch in ".^$*+?{}[]|()":
                return None
            else:
                chars.append(ch)
                i += 1
        return anchored, boundary, "".join(chars)

    _add(prefix)
    _expand_wrapper_aliases()
    # Invert ordered mappers from last applied back to checkpoint space (reversing
    # WeightsMapper._map_name_with_shard order: suffix -> prefix -> substr -> regex).
    # Probe `f"{c}."` so trailing-dot rules and component-boundary lookaheads invert cleanly.
    for mapper in reversed(normalize_mappers(hf_to_vllm_mapper)):
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_suffix", {}).items())):
            if not new:
                continue
            for c in list(cands):
                if c.endswith(new):
                    _add(c[: -len(new)] + orig)
                probe_w = f"{c}.weight"
                if probe_w.endswith(new):
                    inv_w = probe_w[: -len(new)] + orig
                    if inv_w.endswith(".weight"):
                        _add(inv_w[: -len(".weight")])
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_prefix", {}).items())):
            if not new:
                continue
            for c in list(cands):
                probe = f"{c}."
                if probe.startswith(new):
                    _add((orig + probe[len(new) :]).removesuffix("."))
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_substr", {}).items())):
            if not new:
                continue
            for c in list(cands):
                probe = f"{c}."
                pos = probe.find(new)
                while pos != -1:
                    inv = probe[:pos] + orig + probe[pos + len(new) :]
                    if inv.replace(orig, new, 1) == probe:
                        _add(inv.removesuffix("."))
                    pos = probe.find(new, pos + 1)
        for orig_rx, new in reversed(list(getattr(mapper, "orig_to_new_regex", {}).items())):
            if not new or re.search(r"\\(?:\d|g<)", new):
                continue
            lit = _literal_regex_source(orig_rx)
            if lit is None:
                continue
            anchored, boundary, orig_lit = lit
            if boundary:
                inv_rx = re.compile((r"\A" if anchored else "") + re.escape(new) + r"(?=\.|$)")
                for c in list(cands):
                    inv, count = inv_rx.subn(lambda _m, rep=orig_lit: rep, c)
                    if count:
                        _add(inv)
                continue
            for c in list(cands):
                probe = f"{c}."
                if anchored:
                    if probe.startswith(new):
                        _add((orig_lit + probe[len(new) :]).removesuffix("."))
                elif new in probe:
                    _add(probe.replace(new, orig_lit).removesuffix("."))
                    pos = probe.find(new)
                    while pos != -1:
                        inv = probe[:pos] + orig_lit + probe[pos + len(new) :]
                        if inv.replace(orig_lit, new) == probe:
                            _add(inv.removesuffix("."))
                        pos = probe.find(new, pos + 1)
        _expand_wrapper_aliases()
    return cands


def _pat_matches_prefix(candidate: str, pat: str) -> bool:
    """Match an exclusion pattern against a candidate prefix without cross-layer substring leaks."""
    if not pat:
        return False
    if pat.startswith("re:"):
        return re.search(pat[3:], candidate) is not None
    if any(ch in pat for ch in "*?["):
        return fnmatch.fnmatchcase(candidate, pat) or fnmatch.fnmatchcase(candidate, f"*.{pat}")
    norm = pat.rstrip(".")
    if not norm:
        return False
    return (
        candidate == norm
        or candidate.startswith(f"{norm}.")
        or candidate.endswith(f".{norm}")
        or f".{norm}." in candidate
    )


def _is_excluded(
    prefix: str,
    exclusions: Sequence[str],
    hf_to_vllm_mapper: Any = None,
) -> bool:
    if not exclusions:
        return False
    cands = prefix_variants(prefix, hf_to_vllm_mapper)
    for pat in exclusions:
        if any(_pat_matches_prefix(c, pat) for c in cands):
            return True
    return False


def _normalize_model_ref(ref: str | Path, *, revision: str | None = None) -> str:
    """Apply vLLM's offline HF snapshot resolution then model redirect (matching vLLM order)."""
    s = str(ref).strip()
    if not s:
        return ""
    try:
        import huggingface_hub
        from vllm.transformers_utils.repo_utils import get_model_path
        from vllm.transformers_utils.utils import maybe_model_redirect

        if not os.path.exists(s) and huggingface_hub.constants.HF_HUB_OFFLINE:
            try:
                s = str(get_model_path(s, revision))
            except Exception:
                pass
        return maybe_model_redirect(s)
    except Exception:
        return s


def _same_model_ref(
    a: Any,
    b: Any,
    *,
    a_revision: str | None = None,
    b_revision: str | None = None,
) -> bool:
    """Compare two model references (local paths, symlinks, redirects, or HF repo IDs)."""
    if not a or not b:
        return False
    sa = _normalize_model_ref(a, revision=a_revision)
    sb = _normalize_model_ref(b, revision=b_revision)
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    pa = Path(sa).expanduser()
    pb = Path(sb).expanduser()
    try:
        if pa.exists() and pb.exists():
            return pa.resolve() == pb.resolve()
    except OSError:
        pass
    return os.path.normpath(sa) == os.path.normpath(sb)
