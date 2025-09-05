"""Adaptive Keyframe Sampling (AKS) implementation.
Simplified but faithful to: "Adaptive Keyframe Sampling for Long Video Understanding".
Focuses on fast runtime for inference (no gradient).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Protocol

import numpy as np


class FrameScorer(Protocol):
    """Interface to compute relevance scores r(Q, F_t) for each frame."""

    def score(
        self,
        prompt: str,
        frames: Sequence,  # generic container, e.g. np.ndarray images or None
        timestamps: Sequence[float],
    ) -> np.ndarray:  # shape (T,)
        ...


@dataclass
class AKSConfig:
    M: int = 8  # number of keyframes to select
    L: int = 4  # max recursion depth
    s_thr: float = 0.4  # judge&split threshold


@dataclass
class AKSResult:
    indices: List[int]
    scores: np.ndarray  # all scores length T
    strategy: str


class AKS:
    """Adaptive Keyframe Sampling class."""

    def __init__(self, scorer: FrameScorer, cfg: AKSConfig | None = None):
        self.scorer = scorer
        self.cfg = cfg or AKSConfig()

    # ---------------- public ----------------
    def select(
        self,
        prompt: str,
        frames: Sequence,
        timestamps: Sequence[float],
        strategy: str = "ADA",
    ) -> AKSResult:
        T = len(timestamps)
        assert T > 0, "No frames provided"
        assert 1 <= self.cfg.M <= T, "M must be within [1, T]"

        scores = self.scorer.score(prompt, frames, timestamps).astype(np.float32)
        if len(scores) != T:
            raise ValueError("scorer returned wrong length")

        st = strategy.upper()
        if st == "UNI":
            idx = self._uniform_indices(T, self.cfg.M)
        elif st == "TOP":
            idx = self._top_indices(scores, self.cfg.M)
        elif st == "BIN":
            idx = self._bin_indices(scores, self.cfg.M)
        elif st == "ADA":
            idx = self._ada_indices(scores, self.cfg.M, self.cfg.L, self.cfg.s_thr)
        else:
            raise ValueError(f"Unknown strategy {strategy}")

        return AKSResult(indices=sorted(idx), scores=scores, strategy=st)

    # ---------------- private helpers ----------------
    @staticmethod
    def _uniform_indices(T: int, M: int) -> List[int]:
        if M == 1:
            return [T // 2]
        return [int(round(p)) for p in np.linspace(0, T - 1, M)]

    @staticmethod
    def _top_indices(scores: np.ndarray, M: int) -> List[int]:
        M = min(M, len(scores))
        top = np.argpartition(scores, -M)[-M:]
        return sorted(top.tolist(), key=lambda i: (-scores[i], i))[:M]

    @staticmethod
    def _bin_indices(scores: np.ndarray, M: int) -> List[int]:
        T = len(scores)
        nbins = min(T, int(2 ** int(np.ceil(np.log2(M)))))  # power of two ≥ M
        bins = np.array_split(np.arange(T), nbins)
        champs = [int(b[np.argmax(scores[b])]) for b in bins if len(b) > 0]
        if len(champs) > M:
            champs = sorted(champs, key=lambda i: (-scores[i], i))[:M]
        return champs

    def _ada_indices(
        self, scores: np.ndarray, M: int, L: int, s_thr: float
    ) -> List[int]:
        T = len(scores)
        all_idx = np.arange(T)

        def recurse(idx: np.ndarray, m: int, depth: int) -> List[int]:
            if m <= 0 or len(idx) == 0:
                return []
            if m == 1 or depth >= L:
                return [int(idx[int(np.argmax(scores[idx]))])]

            seg_scores = scores[idx]
            s_all = float(seg_scores.mean())
            s_top = float(np.sort(seg_scores)[-m:].mean())
            if (s_top - s_all) >= s_thr:
                top_local = idx[np.argpartition(seg_scores, -m)[-m:]]
                top_local = sorted(top_local.tolist(), key=lambda i: (-scores[i], i))[:m]
                return top_local
            left_idx, right_idx = np.array_split(idx, 2)
            m_left = m // 2
            m_right = m - m_left
            return recurse(left_idx, m_left, depth + 1) + recurse(
                right_idx, m_right, depth + 1
            )

        selected = recurse(all_idx, M, 0)
        if len(selected) < M:
            remain = [i for i in self._top_indices(scores, M) if i not in selected]
            selected += remain[: M - len(selected)]
        if len(selected) > M:
            selected = sorted(selected, key=lambda i: (-scores[i], i))[:M]
        return selected


__all__ = ["AKS", "AKSConfig", "AKSResult", "FrameScorer"]
