"""Utility functions for advanced video selection based on multi-criteria,
 temporal consistency and semantic coherence.
These algorithms are adapted from the user's specification.
"""
from __future__ import annotations

from collections import defaultdict
from typing import List, Dict

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity  # Optional heavy import; falls back if not installed

# --- Multi-Criteria Decision Making ------------------------------------------------------

def select_video_by_multi_criteria(results: List[Dict], weights: Dict[str, float] | None = None) -> str:
    """Select best video among *results* using weighted multi-criteria analysis.
    *results* is a flat list of frame dicts returned by searcher, each containing
        video_id, score, frame_idx (others ignored).
    Returns video_id with highest weighted score.
    """
    if not results:
        return ""

    if weights is None:
        weights = {
            "avg_score": 0.4,
            "max_score": 0.3,
            "frame_count": 0.2,
            "score_variance": 0.1,
        }

    video_metrics: Dict[str, Dict] = defaultdict(lambda: {
        "scores": [],
    })

    # Collect scores per video
    for res in results:
        video_metrics[res["video_id"]]["scores"].append(res.get("score", 0.0))

    # Compute weighted scores
    final_scores: Dict[str, float] = {}
    total_frames = len(results)

    for v_id, metrics in video_metrics.items():
        scores = np.array(metrics["scores"], dtype=float)
        if scores.size == 0:
            continue
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        frame_count = scores.size / total_frames
        score_variance = 1.0 / (1.0 + np.std(scores))  # Higher when variance low

        final_scores[v_id] = (
            weights["avg_score"] * avg_score +
            weights["max_score"] * max_score +
            weights["frame_count"] * frame_count +
            weights["score_variance"] * score_variance
        )

    if not final_scores:
        return results[0]["video_id"]

    return max(final_scores.items(), key=lambda x: x[1])[0]

# --- Temporal Consistency for TRAKE ------------------------------------------------------
import itertools

def _calculate_temporal_score(frame_indices: List[int], candidate_scores: List[float], optimal_gap: int = 30) -> float:
    """Compute temporal consistency score given frame indices and their frame scores."""
    if not frame_indices:
        return 0.0
    frame_indices = sorted(frame_indices)
    base_score = np.mean(candidate_scores)

    if len(frame_indices) == 1:
        return base_score

    gaps = [frame_indices[i+1] - frame_indices[i] for i in range(len(frame_indices)-1)]
    gap_scores = [np.exp(-abs(g - optimal_gap) / optimal_gap) for g in gaps]
    temporal_bonus = np.mean(gap_scores)
    return base_score * (1 + 0.3 * temporal_bonus)

def select_video_by_temporal_consistency(per_event_candidates: List[List[Dict]]) -> str:
    """Select video with highest temporal consistency across event candidates.
    *per_event_candidates* is list (per event) of list of candidate dicts.
    Returns video_id.
    """
    video_temporal_scores: Dict[str, float] = defaultdict(float)

    for combo in itertools.product(*per_event_candidates):
        video_ids = {c["video_id"] for c in combo}
        if len(video_ids) != 1:
            continue  # Mixed videos
        v_id = next(iter(video_ids))
        frame_idxs = [c["frame_idx"] for c in combo]
        scores = [c.get("score", 0.0) for c in combo]
        score = _calculate_temporal_score(frame_idxs, scores)
        video_temporal_scores[v_id] = max(video_temporal_scores[v_id], score)

    if video_temporal_scores:
        return max(video_temporal_scores.items(), key=lambda x: x[1])[0]

    # Fallback: pick video with most candidates
    flat = [c for sub in per_event_candidates for c in sub]
    return select_video_by_multi_criteria(flat)

# --- Semantic Coherence -----------------------------------------------------------------

def select_video_by_semantic_coherence(results: List[Dict], query_embedding: np.ndarray) -> str:
    """Pick video whose frames are semantically coherent and aligned to query_embedding."""
    if not results:
        return ""

    video_embeddings: Dict[str, list] = defaultdict(list)
    video_scores: Dict[str, list] = defaultdict(list)
    for res in results:
        vid = res["video_id"]
        video_embeddings[vid].append(res.get("embedding"))
        video_scores[vid].append(res.get("score", 0.0))

    coherence_scores: Dict[str, float] = {}
    for vid, embs in video_embeddings.items():
        # Filter None embeddings
        embs = [e for e in embs if e is not None]
        if not embs:
            continue
        embs_np = np.stack(embs)
        scores = np.array(video_scores[vid])
        intra_sim = 1.0
        if embs_np.shape[0] > 1:
            sims = cosine_similarity(embs_np)
            intra_sim = np.mean(sims[np.triu_indices_from(sims, k=1)])
        query_align = float(cosine_similarity(query_embedding.reshape(1,-1), embs_np).mean())
        coherence_scores[vid] = (0.6 * query_align + 0.4 * intra_sim) * scores.mean()

    if coherence_scores:
        return max(coherence_scores.items(), key=lambda x: x[1])[0]

    return select_video_by_multi_criteria(results)

__all__ = [
    "select_video_by_multi_criteria",
    "select_video_by_temporal_consistency",
    "select_video_by_semantic_coherence",
]
