"""Enhanced search engine with improved accuracy and multi-criteria decision making.
Upgrades search_kis_fvmr_indexed with better ranking and video selection strategies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from collections import defaultdict, Counter
from dataclasses import dataclass

from .search_kis_fvmr_indexed import FVMRSearcher
from .embedding import encode_text
from .r_score import CandidateRanker, Candidate, TrakeCandidate


@dataclass
class SearchConfig:
    """Enhanced search configuration."""
    diversity_weight: float = 0.2  # Weight for result diversity
    temporal_weight: float = 0.1   # Weight for temporal distribution
    video_consistency_weight: float = 0.3  # Weight for video consistency
    min_frame_gap: int = 10        # Minimum gap between selected frames


class EnhancedFVMRSearcher(FVMRSearcher):
    """Enhanced FVMR searcher with improved accuracy and ranking."""
    
    def __init__(self, config: SearchConfig = None):
        from .global_searcher import GlobalSearcher
        shared = GlobalSearcher.get()
        # Reuse loaded features/metadata to avoid duplicate loading
        self.features = shared.features
        self.metadata = shared.metadata
        self.info = shared.info
        self.config = config or SearchConfig()
        self.ranker = CandidateRanker()
    
    def search_with_diversity(self, query: str, top_k: int = 10) -> List[Dict]:
        """Search with diversity-aware ranking."""
        
        # Get more candidates than needed
        candidates = self.search(query, top_k * 3)
        if not candidates:
            return []
        
        # Apply R-Score based ranking for KIS task
        kis_candidates = [
            Candidate(video_id=c["video_id"], frame_idx=c["frame_idx"], score=c["score"])
            for c in candidates
        ]
        ranked_candidates = self.ranker.rank_kis_candidates(kis_candidates)
        
        # Convert back to dict format and apply diversity filtering
        ranked_dicts = [
            {"video_id": c.video_id, "frame_idx": c.frame_idx, "score": c.score}
            for c in ranked_candidates
        ]
        
        diverse_results = self._apply_diversity_filter(ranked_dicts, top_k)
        return diverse_results
    
    def _apply_diversity_filter(self, candidates: List[Dict], target_k: int) -> List[Dict]:
        """Apply diversity filtering to avoid duplicate/similar frames."""
        
        if len(candidates) <= target_k:
            return candidates
        
        selected = [candidates[0]]  # Always take the best
        remaining = candidates[1:]
        
        while len(selected) < target_k and remaining:
            best_candidate = None
            best_score = -1
            best_idx = -1
            
            for i, candidate in enumerate(remaining):
                # Calculate diversity score
                diversity_score = self._calculate_diversity_score(candidate, selected)
                
                # Combine with original relevance score
                combined_score = (
                    candidate["score"] * (1 - self.config.diversity_weight) +
                    diversity_score * self.config.diversity_weight
                )
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_candidate = candidate
                    best_idx = i
            
            if best_candidate:
                selected.append(best_candidate)
                remaining.pop(best_idx)
            else:
                break
        
        return selected
    
    def _calculate_diversity_score(self, candidate: Dict, selected: List[Dict]) -> float:
        """Calculate diversity score for a candidate against selected results."""
        
        if not selected:
            return 1.0
        
        video_id = candidate["video_id"]
        frame_idx = candidate["frame_idx"]
        
        # Video diversity: prefer different videos
        video_penalty = 0
        video_counts = Counter(s["video_id"] for s in selected)
        if video_id in video_counts:
            video_penalty = video_counts[video_id] * 0.2
        
        # Frame diversity: prefer distant frames
        frame_penalty = 0
        for sel in selected:
            if sel["video_id"] == video_id:
                gap = abs(sel["frame_idx"] - frame_idx)
                if gap < self.config.min_frame_gap:
                    frame_penalty += 0.3
        
        diversity_score = max(0, 1.0 - video_penalty - frame_penalty)
        return diversity_score
    
    def search_multi_criteria(self, query: str, top_k: int = 10, 
                             criteria: List[str] = None) -> List[Dict]:
        """Multi-criteria search for QA task with R-Score ranking."""
        
        if criteria is None:
            criteria = [query]
        
        # Search with each criterion
        criterion_results = {}
        for i, criterion in enumerate(criteria):
            results = self.search(criterion, top_k * 2)
            criterion_results[f"criterion_{i}"] = results
        
        # Combine results using multi-criteria scoring
        combined_scores = defaultdict(float)
        frame_info = {}
        
        for criterion_name, results in criterion_results.items():
            weight = 1.0 / len(criteria)  # Equal weight for now
            
            for result in results:
                frame_key = f"{result['video_id']}_{result['frame_idx']}"
                combined_scores[frame_key] += result["score"] * weight
                frame_info[frame_key] = result
        
        # Convert to candidates and apply R-Score ranking
        qa_candidates = []
        for frame_key, score in combined_scores.items():
            result = frame_info[frame_key]
            candidate = Candidate(
                video_id=result["video_id"],
                frame_idx=result["frame_idx"],
                score=score,
                answer=result.get("answer", "")
            )
            qa_candidates.append(candidate)
        
        # Apply R-Score based ranking for QA
        ranked_candidates = self.ranker.rank_qa_candidates(qa_candidates)
        
        # Convert back to dict format
        final_results = []
        for rank, candidate in enumerate(ranked_candidates[:top_k], 1):
            result = {
                "video_id": candidate.video_id,
                "frame_idx": candidate.frame_idx,
                "score": candidate.score,
                "rank": rank,
                "answer": candidate.answer
            }
            final_results.append(result)
        
        return final_results
    
    def search_temporal_ensemble(self, queries: List[str], top_k: int = 10) -> Tuple[str, List[Dict]]:
        """Temporal ensemble search for TRAKE task with better video selection."""
        
        # Step 1: Combined query for video selection
        combined_query = " AND ".join(queries)
        video_candidates = self.search(combined_query, top_k=20)
        
        # Step 2: Score videos based on all queries
        video_scores = defaultdict(list)
        
        for query in queries:
            results = self.search(query, top_k=10)
            for result in results:
                video_id = result["video_id"]
                video_scores[video_id].append(result["score"])
        
        # Step 3: Select best video using ensemble scoring
        best_video = None
        best_score = -1
        
        for video_id, scores in video_scores.items():
            if len(scores) >= len(queries) * 0.5:  # Video must have results for most queries
                # Ensemble score: mean + consistency bonus
                mean_score = np.mean(scores)
                consistency_bonus = 1.0 - np.std(scores) if len(scores) > 1 else 0
                ensemble_score = mean_score + consistency_bonus * 0.1
                
                if ensemble_score > best_score:
                    best_score = ensemble_score
                    best_video = video_id
        
        # Step 4: Get detailed results for selected video
        if best_video is None:
            best_video = video_candidates[0]["video_id"] if video_candidates else "L21_V001"
        
        # Get frames for each query in the selected video
        video_results = []
        for query in queries:
            results = self.search(query, top_k=50)
            video_frames = [r for r in results if r["video_id"] == best_video]
            if video_frames:
                video_results.extend(video_frames[:5])  # Top 5 per query
        
        # Remove duplicates and ensure temporal diversity
        unique_results = self._ensure_temporal_diversity(video_results)
        
        # Apply R-Score ranking for TRAKE candidates
        trake_candidates = [
            TrakeCandidate(
                video_id=best_video,
                frame_indices=[r["frame_idx"] for r in unique_results],
                score=np.mean([r["score"] for r in unique_results])
            )
        ]
        ranked_trake = self.ranker.rank_trake_candidates(trake_candidates)
        
        if ranked_trake:
            best_candidate = ranked_trake[0]
            # Rebuild results with ranked frame indices
            ranked_results = []
            for frame_idx in best_candidate.frame_indices:
                # Find original result for this frame
                for r in unique_results:
                    if r["frame_idx"] == frame_idx:
                        ranked_results.append(r)
                        break
            return best_video, ranked_results[:top_k]
        
        return best_video, unique_results[:top_k]
    
    def _ensure_temporal_diversity(self, results: List[Dict]) -> List[Dict]:
        """Ensure temporal diversity in frame selection."""
        
        if len(results) <= 1:
            return results
        
        # Sort by score first
        results.sort(key=lambda x: x["score"], reverse=True)
        
        selected = [results[0]]
        
        for candidate in results[1:]:
            # Check temporal distance from selected frames
            min_gap = min(
                abs(candidate["frame_idx"] - sel["frame_idx"]) 
                for sel in selected
            )
            
            if min_gap >= self.config.min_frame_gap:
                selected.append(candidate)
            elif len(selected) < 3:  # Allow some close frames if we have few results
                selected.append(candidate)
        
        return selected


__all__ = ["EnhancedFVMRSearcher", "SearchConfig"]
