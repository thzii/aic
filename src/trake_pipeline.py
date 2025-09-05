"""Pipeline for TRAKE (Temporal event grounding with multiple keyframes).

Simplified implementation inspired by TRACE paper. For each event sentence:
1. Translate to English (LLM).
2. Search best frame via KIS (FVMR) searcher.
3. Enforce single video consistency by majority vote.
4. Output ordered frame indices.

This is NOT the full TRACE causal modeling but provides a fast heuristic baseline
integrated with our existing search infrastructure.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple

from .llm_utils import translate_to_en
from .search_kis_fvmr_indexed import FVMRSearcher
from .global_searcher import GlobalSearcher
from .fixed_trake import FixedTrakeEngine, FixedTrakeConfig


_EVENT_PATTERN = re.compile(r"^E\d+[:：]\s*(.+)")  # E1: xxxx


def _parse_events(text: str) -> List[str]:
    """Extract ordered event descriptions from raw multiline query text."""
    events: List[str] = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = _EVENT_PATTERN.match(line)
        if m:
            events.append(m.group(1).strip())
        else:
            events.append(line)  # fallback: treat as description
    if not events:
        raise ValueError("No events detected in query text")
    return events


@dataclass
class TrakeConfig:
    # Configs for the fixed engine
    top_k_search: int = 20
    min_frame_gap: int = 10


class TrakeEngine:
    """Heuristic engine to ground sequence of events to keyframes."""

    def __init__(self, cfg: TrakeConfig | None = None):
        self.cfg = cfg or TrakeConfig()
        fixed_cfg = FixedTrakeConfig(
            top_k_search=self.cfg.top_k_search,
            min_frame_gap=self.cfg.min_frame_gap
        )
        self.fixed_engine = FixedTrakeEngine(cfg=fixed_cfg)

    # ---------------- public ----------------
    def ground(self, query_text: str) -> Tuple[str, List[int]]:
        """Return (video_id, [frame_idx list]) matching events order."""
        return self.fixed_engine.ground(query_text)

    def ground_with_multiple_candidates(self, query_text: str, max_candidates: int = 100) -> List[Tuple[str, List[int]]]:
        return self.fixed_engine.ground_with_multiple_candidates(query_text, max_candidates)


__all__ = ["TrakeEngine", "TrakeConfig"]
