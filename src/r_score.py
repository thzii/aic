"""
R-Score implementation for AIC 2025 evaluation criteria.
Implements the scoring formulas for KIS, QA, and TRAKE tasks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np


@dataclass
class GroundTruth:
    """Ground truth data structure."""
    video_id: str
    frame_ranges: List[Tuple[int, int]]  # List of (start, end) frame ranges
    answer: Optional[str] = None  # For QA tasks


@dataclass
class Candidate:
    """Candidate answer structure."""
    video_id: str
    frame_idx: int
    answer: Optional[str] = None  # For QA tasks
    score: float = 0.0  # Search relevance score


@dataclass
class TrakeCandidate:
    """TRAKE candidate with multiple frames."""
    video_id: str
    frame_indices: List[int]
    score: float = 0.0


class RScoreCalculator:
    """Calculate R-Score for different task types."""
    
    @staticmethod
    def calculate_kis_rscore(candidate: Candidate, gt: GroundTruth) -> float:
        """
        Calculate R-Score for Textual-KIS task.
        R-Score(ri) = I(vi = GTv ∧ idi ∈ [s,e])
        """
        # Check video match
        if candidate.video_id != gt.video_id:
            return 0.0
        
        # Check if frame is in any valid range
        for start, end in gt.frame_ranges:
            if start <= candidate.frame_idx <= end:
                return 1.0
        
        return 0.0
    
    @staticmethod
    def calculate_qa_rscore(candidate: Candidate, gt: GroundTruth) -> float:
        """
        Calculate R-Score for Visual Question Answering task.
        R-Score(ri) = I(vi = GTv ∧ idi ∈ [s,e] ∧ ai = GTa)
        """
        # Check video match
        if candidate.video_id != gt.video_id:
            return 0.0
        
        # Check frame range
        frame_in_range = False
        for start, end in gt.frame_ranges:
            if start <= candidate.frame_idx <= end:
                frame_in_range = True
                break
        
        if not frame_in_range:
            return 0.0
        
        # Check answer match (case-insensitive)
        if candidate.answer and gt.answer:
            if candidate.answer.lower().strip() == gt.answer.lower().strip():
                return 1.0
        
        return 0.0
    
    @staticmethod
    def calculate_trake_rscore(candidate: TrakeCandidate, gt_list: List[GroundTruth]) -> float:
        """
        Calculate R-Score for Temporal-alignment (TRAKE) task.
        R-Score(ri) = (1/N) * Σ I(idi,j ∈ [sj,ej]) if vi = GTv, else 0
        """
        if not gt_list:
            return 0.0
        
        # Check video match (all GT should have same video_id)
        gt_video = gt_list[0].video_id
        if candidate.video_id != gt_video:
            return 0.0
        
        # Calculate frame matches
        n_events = len(gt_list)
        n_candidate_frames = len(candidate.frame_indices)
        
        if n_candidate_frames != n_events:
            # If number of frames doesn't match, score proportionally
            n_events = min(n_events, n_candidate_frames)
        
        matches = 0
        for j in range(n_events):
            if j < len(candidate.frame_indices):
                frame_idx = candidate.frame_indices[j]
                # Check if frame is in the j-th event's valid range
                if j < len(gt_list):
                    for start, end in gt_list[j].frame_ranges:
                        if start <= frame_idx <= end:
                            matches += 1
                            break
        
        return matches / n_events if n_events > 0 else 0.0


class FinalScoreCalculator:
    """Calculate final score using R@k methodology."""
    
    @staticmethod
    def calculate_final_score(r_scores: List[float]) -> float:
        """
        Calculate final score using the formula:
        Final Score = (1/5) * Σ R@k for k ∈ {1,5,20,50,100}
        """
        k_values = [1, 5, 20, 50, 100]
        r_at_k_scores = []
        
        for k in k_values:
            # R@k = max R-Score in top k results
            top_k_scores = r_scores[:k] if len(r_scores) >= k else r_scores
            r_at_k = max(top_k_scores) if top_k_scores else 0.0
            r_at_k_scores.append(r_at_k)
        
        return sum(r_at_k_scores) / len(k_values)


class CandidateRanker:
    """Rank candidates using R-Score estimation."""
    
    def __init__(self):
        self.calculator = RScoreCalculator()
    
    def estimate_frame_quality(self, frame_idx: int, video_duration_frames: int = 1500) -> float:
        """
        Estimate frame quality based on position and characteristics.
        Returns a score between 0 and 1.
        """
        # Avoid extreme start/end frames (often black or transition frames)
        if frame_idx < 30:  # First second
            return 0.3
        elif frame_idx > video_duration_frames - 30:  # Last second
            return 0.4
        elif frame_idx < 150:  # First 5 seconds
            return 0.7
        elif frame_idx > video_duration_frames - 150:  # Last 5 seconds
            return 0.7
        else:
            # Middle frames are generally better
            return 1.0
    
    def estimate_temporal_consistency(self, frames: List[int]) -> float:
        """
        Estimate temporal consistency for TRAKE tasks.
        Returns higher scores for well-distributed, chronologically ordered frames.
        """
        if len(frames) <= 1:
            return 1.0
        
        # Check if frames are in chronological order
        is_ordered = all(frames[i] <= frames[i+1] for i in range(len(frames)-1))
        if not is_ordered:
            return 0.3
        
        # Check frame gaps
        gaps = [frames[i+1] - frames[i] for i in range(len(frames)-1)]
        
        # Prefer reasonable gaps (5-100 frames)
        good_gaps = sum(1 for gap in gaps if 5 <= gap <= 100)
        gap_score = good_gaps / len(gaps) if gaps else 1.0
        
        return gap_score
    
    def rank_kis_candidates(self, candidates: List[Candidate]) -> List[Candidate]:
        """Rank KIS candidates using estimated quality scores."""
        scored_candidates = []
        
        for candidate in candidates:
            # Combine search relevance with frame quality estimation
            frame_quality = self.estimate_frame_quality(candidate.frame_idx)
            
            # Weighted combination
            estimated_score = 0.7 * candidate.score + 0.3 * frame_quality
            
            scored_candidate = Candidate(
                video_id=candidate.video_id,
                frame_idx=candidate.frame_idx,
                score=estimated_score
            )
            scored_candidates.append(scored_candidate)
        
        # Sort by estimated score (descending)
        return sorted(scored_candidates, key=lambda x: x.score, reverse=True)
    
    def rank_qa_candidates(self, candidates: List[Candidate]) -> List[Candidate]:
        """Rank QA candidates using estimated quality scores."""
        scored_candidates = []
        
        for candidate in candidates:
            # For QA, frame quality and answer relevance are both important
            frame_quality = self.estimate_frame_quality(candidate.frame_idx)
            
            # Answer quality estimation (simplified)
            answer_quality = 1.0  # Would need more sophisticated NLP analysis
            if candidate.answer:
                # Prefer longer, more detailed answers
                answer_length_score = min(len(candidate.answer) / 50.0, 1.0)
                answer_quality = 0.5 + 0.5 * answer_length_score
            
            # Weighted combination
            estimated_score = (
                0.5 * candidate.score +  # Search relevance
                0.3 * frame_quality +    # Frame quality
                0.2 * answer_quality     # Answer quality
            )
            
            scored_candidate = Candidate(
                video_id=candidate.video_id,
                frame_idx=candidate.frame_idx,
                answer=candidate.answer,
                score=estimated_score
            )
            scored_candidates.append(scored_candidate)
        
        return sorted(scored_candidates, key=lambda x: x.score, reverse=True)
    
    def rank_trake_candidates(self, candidates: List[TrakeCandidate]) -> List[TrakeCandidate]:
        """Rank TRAKE candidates using estimated quality scores."""
        scored_candidates = []
        
        for candidate in candidates:
            # Frame quality for all frames
            frame_qualities = [
                self.estimate_frame_quality(frame_idx) 
                for frame_idx in candidate.frame_indices
            ]
            avg_frame_quality = np.mean(frame_qualities) if frame_qualities else 0.0
            
            # Temporal consistency
            temporal_score = self.estimate_temporal_consistency(candidate.frame_indices)
            
            # Weighted combination
            estimated_score = (
                0.4 * candidate.score +      # Search relevance
                0.3 * avg_frame_quality +    # Average frame quality
                0.3 * temporal_score         # Temporal consistency
            )
            
            scored_candidate = TrakeCandidate(
                video_id=candidate.video_id,
                frame_indices=candidate.frame_indices,
                score=estimated_score
            )
            scored_candidates.append(scored_candidate)
        
        return sorted(scored_candidates, key=lambda x: x.score, reverse=True)


__all__ = [
    "RScoreCalculator", 
    "FinalScoreCalculator", 
    "CandidateRanker",
    "GroundTruth", 
    "Candidate", 
    "TrakeCandidate"
]
