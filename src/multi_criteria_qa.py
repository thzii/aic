"""Multi-Criteria Decision Making for QA task.
Implements sophisticated video and frame selection using multiple criteria.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple
from collections import defaultdict
import numpy as np

from .llm_utils import translate_to_en, answer_question
from .enhanced_search import EnhancedFVMRSearcher, SearchConfig
from .visual_qa import multi_frame_qa, analyze_frame_content, load_frame_image


@dataclass
class MultiCriteriaConfig:
    """Configuration for multi-criteria QA."""
    relevance_weight: float = 0.4      # Text relevance to question
    visual_quality_weight: float = 0.3  # Visual content quality
    diversity_weight: float = 0.2       # Result diversity
    temporal_weight: float = 0.1        # Temporal distribution
    max_candidates: int = 50           # Max candidates to analyze


class MultiCriteriaQAEngine:
    """QA Engine using Multi-Criteria Decision Making."""
    
    def __init__(self, config: MultiCriteriaConfig = None):
        self.config = config or MultiCriteriaConfig()
        search_cfg = SearchConfig(
            diversity_weight=self.config.diversity_weight,
            temporal_weight=self.config.temporal_weight
        )
        self.searcher = EnhancedFVMRSearcher(search_cfg)
    
    def answer_multi_criteria(self, question: str, max_answers: int = 100) -> List[Dict]:
        """Generate multiple answers using multi-criteria decision making."""
        
        # 1. Translate question
        en_question = translate_to_en(question)
        
        # 2. Generate multiple search criteria
        search_criteria = self._generate_search_criteria(en_question)
        
        # 3. Multi-criteria search
        candidates = self.searcher.search_multi_criteria(
            en_question, 
            top_k=self.config.max_candidates,
            criteria=search_criteria
        )
        
        # 4. Score candidates using multiple criteria
        scored_candidates = self._score_candidates_multi_criteria(
            en_question, candidates
        )
        
        # 5. Choose best video using multi-criteria video selection
        from .selection_utils import select_video_by_multi_criteria
        best_video = select_video_by_multi_criteria(scored_candidates)
        video_filtered = [c for c in scored_candidates if c["video_id"] == best_video]
        if not video_filtered:
            video_filtered = scored_candidates  # Fallback if filtering empties list
        
        # 6. Select diverse top answers within chosen video
        final_answers = self._select_diverse_answers(
            video_filtered, max_answers
        )
        
        return final_answers
    
    def _generate_search_criteria(self, question: str) -> List[str]:
        """Generate multiple search criteria from the question."""
        
        criteria = [question]  # Original question
        
        # Extract key entities and concepts
        words = question.lower().split()
        
        # Add keyword-based criteria
        if any(word in words for word in ['person', 'people', 'man', 'woman']):
            criteria.append("person human face")
        
        if any(word in words for word in ['color', 'red', 'blue', 'green', 'yellow']):
            color_words = [w for w in words if w in ['red', 'blue', 'green', 'yellow', 'black', 'white']]
            if color_words:
                criteria.append(f"color {' '.join(color_words)}")
        
        if any(word in words for word in ['object', 'thing', 'item']):
            criteria.append("object item thing")
        
        if any(word in words for word in ['action', 'doing', 'activity']):
            criteria.append("action activity movement")
        
        # Add contextual criteria
        if len(words) > 3:
            # Use first and last parts of question
            first_part = " ".join(words[:len(words)//2])
            last_part = " ".join(words[len(words)//2:])
            criteria.extend([first_part, last_part])
        
        return criteria[:5]  # Limit to 5 criteria
    
    def _score_candidates_multi_criteria(self, question: str, candidates: List[Dict]) -> List[Dict]:
        """Score candidates using multiple criteria."""
        
        for candidate in candidates:
            scores = {}
            
            # 1. Relevance score (from search)
            scores['relevance'] = candidate.get('score', 0.5)
            
            # 2. Visual quality score
            scores['visual_quality'] = self._assess_visual_quality(candidate)
            
            # 3. Diversity score (will be calculated later in selection)
            scores['diversity'] = 1.0  # Placeholder
            
            # 4. Temporal score (prefer frames not at extremes)
            scores['temporal'] = self._assess_temporal_position(candidate)
            
            # Calculate weighted combined score
            combined_score = (
                scores['relevance'] * self.config.relevance_weight +
                scores['visual_quality'] * self.config.visual_quality_weight +
                scores['temporal'] * self.config.temporal_weight
            )
            
            candidate['multi_criteria_score'] = combined_score
            candidate['criteria_breakdown'] = scores
        
        return candidates
    
    def _assess_visual_quality(self, candidate: Dict) -> float:
        """Assess visual quality of a frame."""
        
        try:
            video_id = candidate["video_id"]
            frame_idx = candidate["frame_idx"]
            
            image = load_frame_image(video_id, frame_idx)
            if image is None:
                return 0.3  # Low score for missing images
            
            # Simple quality metrics
            width, height = image.size
            aspect_ratio = width / height
            
            # Prefer reasonable aspect ratios and sizes
            size_score = min(1.0, (width * height) / (640 * 480))
            aspect_score = 1.0 - abs(aspect_ratio - 16/9) / 2  # Prefer 16:9
            
            return (size_score + aspect_score) / 2
            
        except Exception:
            return 0.5  # Neutral score on error
    
    def _assess_temporal_position(self, candidate: Dict) -> float:
        """Assess temporal position quality (avoid extreme start/end)."""
        
        frame_idx = candidate["frame_idx"]
        
        # Assume videos have ~1000 frames on average
        # Prefer frames in middle 80% of video
        if frame_idx < 100:  # Very early
            return 0.6
        elif frame_idx > 900:  # Very late
            return 0.6
        else:  # Middle portion
            return 1.0
    
    def _select_diverse_answers(self, candidates: List[Dict], max_answers: int) -> List[Dict]:
        """Select diverse answers avoiding similar frames."""
        
        if len(candidates) <= max_answers:
            return candidates
        
        # Sort by multi-criteria score
        candidates.sort(key=lambda x: x['multi_criteria_score'], reverse=True)
        
        selected = [candidates[0]]  # Always take the best
        used_frames = {candidates[0]["frame_idx"]}
        
        for candidate in candidates[1:]:
            if len(selected) >= max_answers:
                break
            
            frame_idx = candidate["frame_idx"]
            video_id = candidate["video_id"]
            
            # Check diversity constraints
            is_diverse = True
            
            for sel in selected:
                if sel["video_id"] == video_id:
                    gap = abs(sel["frame_idx"] - frame_idx)
                    if gap < self.config.temporal_weight * 100:  # Adaptive gap
                        is_diverse = False
                        break
            
            if is_diverse or len(selected) < 10:  # Allow some close frames if we have few
                selected.append(candidate)
                used_frames.add(frame_idx)
        
        # Generate answers for selected frames
        final_answers = []
        for i, candidate in enumerate(selected):
            try:
                # Create contextual question with frame information
                video_id = candidate["video_id"]
                frame_idx = candidate["frame_idx"]
                contextual_question = f"In video {video_id} at frame {frame_idx}: {question}"
                
                answer = answer_question(contextual_question)
                if not answer or answer.strip() == "":
                    answer = "Unable to answer"
                
                final_answers.append({
                    "video_id": candidate["video_id"],
                    "frame_idx": candidate["frame_idx"],
                    "answer": answer,
                    "rank": i + 1,
                    "score": candidate["multi_criteria_score"],
                    "criteria": candidate.get("criteria_breakdown", {})
                })
                
            except Exception as e:
                print(f"Error generating answer for frame {candidate['frame_idx']}: {e}")
                continue
        
        return final_answers


__all__ = ["MultiCriteriaQAEngine", "MultiCriteriaConfig"]
