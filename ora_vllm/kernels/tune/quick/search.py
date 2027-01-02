"""Shared candidate validation, coarse timing, refinement, and ABBA search loop."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

import torch

from ora_vllm.kernels.tune.quick.cells import MMA_TOL
from ora_vllm.kernels.tune.quick.timing import _abba_confirm_status, _deadline_expired, _rel_l2

logger = logging.getLogger("ora_vllm.tune.quick")

_PlanT = TypeVar("_PlanT")


class SearchStatus(Enum):
    """Terminal outcome of tuning a single M point."""

    WINNER = "winner"
    NO_WINNER = "no_winner"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class SearchResult(Generic[_PlanT]):
    """Typed outcome returned by :func:`search_m_point`."""

    status: SearchStatus
    plan: _PlanT | None = None
    gain: float = 0.0
    drift: float = 0.0

    def __post_init__(self) -> None:
        if self.status is SearchStatus.WINNER and self.plan is None:
            raise ValueError("SearchResult with WINNER status requires a non-None plan")


def search_m_point(
    *,
    label: str,
    m: int,
    base: _PlanT,
    cands: Sequence[_PlanT],
    run_once: Callable[[_PlanT], torch.Tensor],
    make_timer: Callable[[_PlanT], Callable[[], float]],
    min_gain: float,
    deadline: float | None,
    strict_deadline: bool,
    make_ref: Callable[[], torch.Tensor] | None = None,
    check_candidate: Callable[[_PlanT, torch.Tensor, torch.Tensor], bool] | None = None,
    cleanup_candidate: Callable[[], None] | None = None,
    stage2_cands: Callable[[_PlanT], Sequence[_PlanT]] | None = None,
) -> SearchResult[_PlanT]:
    """Validate, coarsely time, optionally refine, and ABBA-confirm candidates at one M point.

    Both deadline modes check ``deadline`` before each validation or coarse-timing candidate
    (and before Stage-2 refinement when supplied). Callers retain their own empty-candidate
    and store-persistence policies:
    - ``strict_deadline=True`` (dense): also checks ``deadline`` before base execution, after
      Stage-1 validation, before ABBA, inside ABBA, and after a passing ABBA.
    - ``strict_deadline=False`` (MoE decode / pass): runs ABBA to completion once entered.
    """
    if strict_deadline and _deadline_expired(deadline):
        return SearchResult(SearchStatus.TIMED_OUT)

    ref = make_ref() if make_ref is not None else run_once(base).clone()

    def _filter_valid(plans: Sequence[_PlanT]) -> tuple[list[_PlanT], bool]:
        ok_plans: list[_PlanT] = []
        timed_out = False
        for p in plans:
            if _deadline_expired(deadline):
                timed_out = True
                break
            try:
                if check_candidate is not None:
                    passed = check_candidate(p, run_once(p), ref)
                else:
                    err = _rel_l2(run_once(p), ref)
                    passed = err <= MMA_TOL
                    if not passed:
                        logger.debug(
                            "%s M=%d: rejecting candidate %s (rel_l2=%.4g > %.4g)",
                            label,
                            m,
                            p,
                            err,
                            MMA_TOL,
                        )
                if passed:
                    ok_plans.append(p)
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s M=%d: skipping candidate %s (%s)", label, m, p, exc)
            finally:
                if cleanup_candidate is not None:
                    cleanup_candidate()
        return ok_plans, timed_out

    valid_cands, timed_out = _filter_valid(cands)
    if (strict_deadline and _deadline_expired(deadline)) or timed_out:
        return SearchResult(SearchStatus.TIMED_OUT)
    if not valid_cands and stage2_cands is None:
        return SearchResult(SearchStatus.NO_WINNER)

    base_timer = make_timer(base)
    base_us = base_timer()
    best_p, best_us = base, base_us
    for p in valid_cands:
        if _deadline_expired(deadline):
            return SearchResult(SearchStatus.TIMED_OUT)
        cand_us = make_timer(p)()
        if cand_us < best_us:
            best_p, best_us = p, cand_us

    if stage2_cands is not None:
        if _deadline_expired(deadline):
            return SearchResult(SearchStatus.TIMED_OUT)
        extra, s2_timed_out = _filter_valid(stage2_cands(best_p))
        if s2_timed_out:
            return SearchResult(SearchStatus.TIMED_OUT)
        for p in extra:
            if _deadline_expired(deadline):
                return SearchResult(SearchStatus.TIMED_OUT)
            cand_us = make_timer(p)()
            if cand_us < best_us:
                best_p, best_us = p, cand_us

    if best_p == base:
        return SearchResult(SearchStatus.NO_WINNER)
    if strict_deadline and _deadline_expired(deadline):
        return SearchResult(SearchStatus.TIMED_OUT)

    abba_deadline = deadline if strict_deadline else None
    ok, abba_timed_out, gain, drift = _abba_confirm_status(
        base_timer, make_timer(best_p), min_gain=min_gain, deadline=abba_deadline
    )
    if abba_timed_out:
        return SearchResult(SearchStatus.TIMED_OUT)
    if not ok:
        return SearchResult(SearchStatus.NO_WINNER)
    if strict_deadline and _deadline_expired(deadline):
        return SearchResult(SearchStatus.TIMED_OUT)
    return SearchResult(SearchStatus.WINNER, best_p, gain, drift)
