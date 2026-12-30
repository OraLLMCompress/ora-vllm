"""``ora-vllm serve`` subcommand, argument forwarding, and GGUF draft wiring."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

_REDACTED_FORWARD_FLAGS = frozenset(
    {
        "--api-key",
        "--hf-token",
        "--token",
        "--ssl-keyfile",
    }
)


def _redact_cli_args(args_list: list[str]) -> list[str]:
    """Redact credential-bearing forwarded CLI arguments before printing a preview."""
    redacted: list[str] = []
    hide_values = False
    for tok in args_list:
        if tok.startswith("--"):
            hide_values = False
            eq_idx = tok.find("=")
            if eq_idx != -1:
                flag_raw, _val = tok[:eq_idx], tok[eq_idx + 1 :]
                if flag_raw.replace("_", "-") in _REDACTED_FORWARD_FLAGS:
                    redacted.append(f"{flag_raw}=<REDACTED>")
                    continue
            elif tok.replace("_", "-") in _REDACTED_FORWARD_FLAGS:
                redacted.append(tok)
                hide_values = True
                continue
            redacted.append(tok)
        elif hide_values:
            redacted.append("<REDACTED>")
        else:
            redacted.append(tok)
    return redacted


def _build_serve_parser() -> argparse.ArgumentParser:
    from ora_vllm.kernels.config import switches

    p = argparse.ArgumentParser(
        prog="ora-vllm serve",
        description="Launch stock `vllm serve` with direct .gguf streaming or packed checkpoints.",
        allow_abbrev=False,
    )
    p.add_argument("model", help="Path to a raw .gguf file or packed checkpoint directory")
    p.add_argument(
        "--base-model",
        default=None,
        help="HF base config/tokenizer directory or repo ID for raw .gguf streaming",
    )
    p.add_argument(
        "--moe-vram-gb",
        default=None,
        help="Per-rank VRAM budget for routed MoE experts ('auto' or GiB float); overflow pins in host RAM via THP UVA",
    )
    p.add_argument(
        "--offload-experts",
        action="store_true",
        help=(
            "Pin all routed MoE expert wires in host RAM via UVA (sets ORA_MOE_OFFLOAD=1; "
            "with --moe-hot-experts, keeps explicit hot experts on GPU, unlike --moe-vram-gb 0)"
        ),
    )
    p.add_argument(
        "--host-embedding",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Pin untied embed_tokens in host RAM via UVA (0 B weight VRAM when direct UVA succeeds; "
            "sets ORA_HOST_EMBEDDING=1/0)"
        ),
    )
    p.add_argument(
        "--tuning-file",
        default=None,
        help="Path to an `ora-vllm tune` JSON artifact (sets ORA_TUNING_FILE)",
    )
    p.add_argument(
        "--print-command",
        action="store_true",
        help="Print the resolved ORA_* environment and stock vLLM command without launching it",
    )

    adv = p.add_argument_group("advanced options")
    adv.add_argument(
        "--gguf-prefill-mode",
        default=None,
        choices=switches.REGISTRY["ORA_PREFILL_MODE"].choices,
        help="Dense GGUF large-M prefill mode: exact 'bf16' (default), rotated INT8 'int8', or 'auto'",
    )
    adv.add_argument(
        "--exl3-prefill-mode",
        default=None,
        choices=switches.REGISTRY["ORA_EXL3_PREFILL_MODE"].choices,
        help="Dense EXL3 prefill accumulator: 'fp32_accum' (default), 'fp16_accum', or 'auto'",
    )
    adv.add_argument(
        "--moe-hot-experts",
        default=None,
        help="Path to a JSON hot-expert profile prioritizing GPU-resident experts (sets ORA_MOE_HOT_EXPERTS)",
    )
    adv.add_argument(
        "--engram-path",
        default=None,
        help="Path to a standalone GGUF Engram table (sets ORA_GGUF_ENGRAM_PATH)",
    )
    adv.add_argument(
        "--engram-quant",
        default=None,
        choices=switches.REGISTRY["ORA_ENGRAM_QUANT"].choices,
        help="Host Engram table quantization: 'auto' (default), 'fp8', or 'mxfp4'",
    )
    adv.add_argument(
        "--rope-layout",
        default=None,
        choices=switches.REGISTRY["ORA_GGUF_ROPE_LAYOUT"].choices,
        help="RoPE row layout override for raw .gguf streaming (default: inherit env or 'auto')",
    )
    return p


def _extract_flag_value(tokens: list[str], names: frozenset[str]) -> tuple[int | None, str | None, str | None, bool]:
    """Locate the first CLI flag in ``names``, returning ``(val_idx, flag, value, eq_mode)``."""
    for i, tok in enumerate(tokens):
        if "=" in tok:
            f_part, v_part = tok.split("=", 1)
            norm = f_part.replace("_", "-") if f_part.startswith("--") else f_part
            if norm in names:
                return i, f_part, v_part, True
        else:
            norm = tok.replace("_", "-") if tok.startswith("--") else tok
            if norm in names and i + 1 < len(tokens):
                return i + 1, tok, tokens[i + 1], False
    return None, None, None, False


def _merge_ora_gguf_draft_load_config(
    spec_obj: dict[str, Any], parser: argparse.ArgumentParser
) -> dict[str, Any]:
    """Ensure ``draft_load_config.load_format`` is ``'ora_gguf'``, preserving other keys."""
    updated = dict(spec_obj)
    dlc = updated.get("draft_load_config")
    if dlc is None:
        updated["draft_load_config"] = {"load_format": "ora_gguf"}
        return updated
    if not isinstance(dlc, dict):
        parser.error("speculative_config.draft_load_config must be a JSON object")
    dlc_copy = dict(dlc)
    existing_fmt = dlc_copy.get("load_format")
    if existing_fmt not in (None, "auto", "ora_gguf"):
        parser.error(
            f"Incompatible draft_load_config.load_format={existing_fmt!r} for a raw .gguf draft; "
            "use 'ora_gguf' or omit it"
        )
    dlc_copy["load_format"] = "ora_gguf"
    updated["draft_load_config"] = dlc_copy
    return updated


def _maybe_prepare_gguf_draft_in_extra(
    extra: list[str],
    *,
    target_is_gguf: bool,
    target_model: str,
    base_model: str | None,
    env: dict[str, str],
    parser: argparse.ArgumentParser,
) -> tuple[list[str], bool]:
    """Detect a raw ``.gguf`` draft across vLLM speculative flags and wire ``ora_gguf`` cleanly.

    Supports ``--speculative-config``, ``-sc``, ``--spec-model``, and
    ``--speculative-config.model``. Returns ``(updated_extra, need_ora_gguf_config_format)``.
    """
    out = list(extra)
    spec_idx, spec_flag, spec_raw, spec_eq = _extract_flag_value(
        out, frozenset({"--speculative-config", "-sc"})
    )
    spec_obj: dict[str, Any] | None = None
    if spec_raw is not None:
        try:
            parsed = json.loads(spec_raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            spec_obj = parsed

    model_idx, m_flag, m_val, _m_eq = _extract_flag_value(
        out, frozenset({"--spec-model", "--speculative-config.model"})
    )
    has_dotted_spec = any(
        tok.replace("_", "-").startswith("--speculative-config.")
        for tok in out
        if tok.startswith("--")
    )
    draft_model: str | None = None
    if spec_obj is not None and isinstance(spec_obj.get("model"), str):
        draft_model = spec_obj["model"]
    elif isinstance(m_val, str):
        draft_model = m_val

    if not draft_model or not draft_model.lower().endswith(".gguf"):
        return out, False

    def _inject_dotted_draft_load_format() -> None:
        dlf_idx, _dlf_flag, dlf_val, _dlf_eq = _extract_flag_value(
            out, frozenset({"--speculative-config.draft-load-config.load-format"})
        )
        if dlf_val is not None:
            if dlf_val != "ora_gguf":
                parser.error(
                    f"Incompatible draft_load_config.load_format={dlf_val!r} for raw .gguf draft; "
                    "omit it or set 'ora_gguf'"
                )
            return
        if dlf_idx is None:
            out.extend(["--speculative-config.draft_load_config.load_format", "ora_gguf"])

    if target_is_gguf:
        # Even with a raw .gguf target, an explicit draft_load_config without load_format
        # would reset draft loading to 'auto' in stock vLLM; merge 'ora_gguf' cleanly.
        if spec_obj is not None and "draft_load_config" in spec_obj and spec_idx is not None and spec_flag is not None:
            merged = _merge_ora_gguf_draft_load_config(spec_obj, parser)
            encoded = json.dumps(merged, separators=(",", ":"))
            out[spec_idx] = f"{spec_flag}={encoded}" if spec_eq else encoded
        elif has_dotted_spec and any(
            tok.replace("_", "-").startswith("--speculative-config.draft-load-config.")
            for tok in out
            if tok.startswith("--")
        ):
            _inject_dotted_draft_load_format()
        return out, False

    # Packed target + raw .gguf draft: validate --config-format if explicitly supplied.
    cf_idx, cf_flag, cf_val, cf_eq = _extract_flag_value(out, frozenset({"--config-format"}))
    if cf_val is not None:
        if cf_val not in ("auto", "ora_gguf"):
            parser.error(
                f"Incompatible --config-format={cf_val!r} with raw .gguf draft {draft_model!r}; "
                "omit --config-format or pass --config-format ora_gguf"
            )
        if cf_val == "auto" and cf_idx is not None and cf_flag is not None:
            out[cf_idx] = f"{cf_flag}=ora_gguf" if cf_eq else "ora_gguf"

    if has_dotted_spec:
        # vLLM's FlexibleArgumentParser collapses --speculative-config.* dotted flags into a
        # trailing JSON argument that overrides any earlier --speculative-config JSON flag.
        _inject_dotted_draft_load_format()
        if spec_obj is not None and spec_idx is not None and spec_flag is not None:
            merged = _merge_ora_gguf_draft_load_config(spec_obj, parser)
            encoded = json.dumps(merged, separators=(",", ":"))
            out[spec_idx] = f"{spec_flag}={encoded}" if spec_eq else encoded
    elif spec_obj is not None and spec_idx is not None and spec_flag is not None:
        merged = _merge_ora_gguf_draft_load_config(spec_obj, parser)
        encoded = json.dumps(merged, separators=(",", ":"))
        out[spec_idx] = f"{spec_flag}={encoded}" if spec_eq else encoded
    elif model_idx is not None:
        if m_flag is not None and m_flag.replace("_", "-") == "--speculative-config.model":
            _inject_dotted_draft_load_format()
        else:
            out.extend(
                [
                    "--speculative-config",
                    json.dumps({"draft_load_config": {"load_format": "ora_gguf"}}, separators=(",", ":")),
                ]
            )

    # Resolve ORA_GGUF_BASE_MODEL for the .gguf draft without setting ORA_GGUF_MODEL_PATH
    # (so the packed target continues delegating to HF/Mistral config & weights).
    draft_path = Path(draft_model)
    resolved_base = base_model or env.get("ORA_GGUF_BASE_MODEL", "").strip()
    if not resolved_base:
        for cand in (draft_path.parent, Path(target_model)):
            if (cand / "config.json").is_file() or (cand / "params.json").is_file():
                resolved_base = str(cand)
                break
    if not resolved_base:
        parser.error(
            "--base-model is required when serving a raw .gguf draft without "
            "sibling config.json/params.json"
        )
    env["ORA_GGUF_BASE_MODEL"] = resolved_base
    return out, True


def _cmd_serve(argv: list[str]) -> int:
    from ora_vllm.kernels.config import switches

    p = _build_serve_parser()
    args, extra = p.parse_known_args(argv)

    if args.offload_experts and args.moe_vram_gb is not None:
        p.error("--offload-experts and --moe-vram-gb are mutually exclusive; use --moe-vram-gb 0 for full offload")

    env = os.environ.copy()
    removed_switches: set[str] = set()

    def _unset_switch(name: str) -> None:
        if name in env:
            env.pop(name, None)
            removed_switches.add(name)

    if args.offload_experts:
        env["ORA_MOE_OFFLOAD"] = "1"
        _unset_switch("ORA_MOE_VRAM_GB")
    if args.moe_vram_gb is not None:
        raw_vram = str(args.moe_vram_gb).strip()
        if raw_vram.lower() != "auto":
            try:
                val = float(raw_vram)
            except ValueError:
                p.error(f"--moe-vram-gb must be 'auto' or a non-negative number, got {args.moe_vram_gb!r}")
            if not math.isfinite(val) or val < 0.0:
                p.error(f"--moe-vram-gb must be finite and >= 0, got {args.moe_vram_gb!r}")
        env["ORA_MOE_VRAM_GB"] = raw_vram
        _unset_switch("ORA_MOE_OFFLOAD")
    if args.host_embedding is not None:
        env["ORA_HOST_EMBEDDING"] = "1" if args.host_embedding else "0"
    if args.tuning_file is not None:
        env["ORA_TUNING_FILE"] = args.tuning_file
    if args.gguf_prefill_mode is not None:
        env["ORA_PREFILL_MODE"] = args.gguf_prefill_mode
    if args.exl3_prefill_mode is not None:
        env["ORA_EXL3_PREFILL_MODE"] = args.exl3_prefill_mode
    if args.moe_hot_experts is not None:
        env["ORA_MOE_HOT_EXPERTS"] = args.moe_hot_experts
    if args.engram_path is not None:
        env["ORA_GGUF_ENGRAM_PATH"] = args.engram_path
    if args.engram_quant is not None:
        env["ORA_ENGRAM_QUANT"] = args.engram_quant
    if args.rope_layout is not None:
        env["ORA_GGUF_ROPE_LAYOUT"] = args.rope_layout

    model_arg = args.model
    target_is_gguf = str(args.model).lower().endswith(".gguf")
    extra, need_draft_gguf_cfg_fmt = _maybe_prepare_gguf_draft_in_extra(
        extra,
        target_is_gguf=target_is_gguf,
        target_model=str(args.model),
        base_model=args.base_model,
        env=env,
        parser=p,
    )
    if target_is_gguf:
        cf_idx, cf_flag, cf_val, cf_eq = _extract_flag_value(extra, frozenset({"--config-format"}))
        if cf_val is not None:
            if cf_val not in ("auto", "ora_gguf"):
                p.error(
                    f"Incompatible --config-format={cf_val!r} for raw .gguf target {args.model!r}; "
                    "omit --config-format or pass --config-format ora_gguf"
                )
            if cf_val == "auto" and cf_idx is not None and cf_flag is not None:
                extra = list(extra)
                extra[cf_idx] = f"{cf_flag}=ora_gguf" if cf_eq else "ora_gguf"
        # Precedence: explicit --base-model > inherited ORA_GGUF_BASE_MODEL > sibling config/params.
        base = args.base_model
        if base is None:
            inherited_base = env.get("ORA_GGUF_BASE_MODEL", "").strip()
            if inherited_base:
                base = inherited_base
            else:
                parent = Path(args.model).parent
                if (parent / "config.json").is_file() or (parent / "params.json").is_file():
                    base = str(parent)
                else:
                    p.error("--base-model is required when serving a raw .gguf without sibling config.json/params.json")
        env["ORA_GGUF_MODEL_PATH"] = str(Path(args.model).resolve())
        env["ORA_GGUF_BASE_MODEL"] = base
        lm_only: bool | None = None
        for tok in extra:
            norm_tok = tok.replace("_", "-") if tok.startswith("--") else tok
            if norm_tok == "--language-model-only":
                lm_only = True
            elif norm_tok == "--no-language-model-only":
                lm_only = False
        if lm_only is True:
            env["ORA_GGUF_SKIP_BASE_WEIGHTS"] = "1"
        elif lm_only is False:
            env["ORA_GGUF_SKIP_BASE_WEIGHTS"] = "0"
        # Pass the HF base directory/repo as --model so stock vLLM's tokenizer and
        # multimodal image-processor config lookups succeed while weights stream
        # directly from ORA_GGUF_MODEL_PATH.
        model_arg = base
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            model_arg,
            "--config-format",
            "ora_gguf",
            "--load-format",
            "ora_gguf",
        ]
        if "--tokenizer" not in extra:
            cmd.extend(["--tokenizer", base])
        if (
            "--enable-extensible-kv-cache" not in extra
            and "--no-enable-extensible-kv-cache" not in extra
            and _is_deepseek41_gguf(args.model)
            and _vllm_has_extensible_kv_cache()
        ):
            # vLLM's extensible KV cache sizing warmup redirects all 9 DeepSeek-V4.1
            # KV cache groups onto physical block 0 simultaneously, where SWA group 5
            # overlaps layer-20's compressed KV group 7 and corrupts FP32 scales.
            cmd.append("--no-enable-extensible-kv-cache")
    else:
        # Explicit non-GGUF CLI target overrides any stale inherited ORA_GGUF_MODEL_PATH.
        _unset_switch("ORA_GGUF_MODEL_PATH")
        cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_arg]
        if need_draft_gguf_cfg_fmt and _extract_flag_value(extra, frozenset({"--config-format"}))[0] is None:
            cmd.extend(["--config-format", "ora_gguf"])
    cmd.extend(extra)
    if args.print_command:
        unset_args: list[str] = []
        for k in sorted(removed_switches):
            if k in switches.REGISTRY and k not in env:
                unset_args.extend(["-u", k])
        set_args = [
            f"{k}={shlex.quote(env[k])}"
            for k in sorted(switches.REGISTRY)
            if env.get(k)
        ]
        safe_cmd = shlex.join(_redact_cli_args(cmd))
        parts: list[str] = []
        if unset_args:
            parts.append("env")
            parts.extend(unset_args)
        parts.extend(set_args)
        parts.append(safe_cmd)
        print(" ".join(parts))
        return 0
    return subprocess.call(cmd, env=env)


def _is_deepseek41_gguf(path: str) -> bool:
    try:
        import struct

        from ora_vllm.plugin.gguf_pack.reader import _OraGGUFReader, discover_gguf_shards

        first = discover_gguf_shards(path)[0]
        with first.open("rb") as f:
            hdr = f.read(24)
            if len(hdr) == 24 and hdr[:4] == b"GGUF":
                ver, _nt, nkv = struct.unpack("<IQQ", hdr[4:24])
                if ver in (2, 3) and nkv >= 1:
                    klen = struct.unpack("<Q", f.read(8))[0]
                    if klen <= 256:
                        key = f.read(klen)
                        vtype = struct.unpack("<I", f.read(4))[0]
                        if key == b"general.architecture" and vtype == 8:
                            vlen = struct.unpack("<Q", f.read(8))[0]
                            arch = f.read(vlen).decode("utf-8", errors="replace")
                            return arch.strip().lower() == "deepseek41"
        arch = _OraGGUFReader(first).metadata.get("general.architecture")
        return str(arch or "").strip().lower() == "deepseek41"
    except Exception:
        return False


def _vllm_has_extensible_kv_cache() -> bool:
    try:
        from vllm.config.cache import CacheConfig

        fields = getattr(CacheConfig, "__dataclass_fields__", None) or getattr(
            CacheConfig, "model_fields", None
        )
        return bool(fields and "enable_extensible_kv_cache" in fields)
    except Exception:
        return False
