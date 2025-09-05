"""Question Answering pipeline integrating translation, question understanding stub, KIS frame search and AKS sampling."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Dict

import numpy as np

from .llm_utils import translate_to_en, answer_question
from .search_kis_fvmr import KISSearcher
from .search_kis_fvmr_indexed import FVMRSearcher 
from .aks import AKS, AKSConfig, FrameScorer
from .embedding import encode_text
from .visual_qa import multi_frame_qa, visual_qa_with_context


class DummyScorer:
    """Compute dot-product between CLIP text embedding of question and frame features."""

    def __init__(self, feats: np.ndarray):
        self._text_vec_cache: Dict[str, np.ndarray] = {}
        self.feats_ref = feats  # just to get dim, feats itself not used

    def score(self, prompt: str, frames: List[np.ndarray], timestamps):  # frames placeholders
        # frames ignored because we have global feats elsewhere. Provide self.feats when calling
        if prompt not in self._text_vec_cache:
            txt_vec = encode_text(prompt)[0]
            self._text_vec_cache[prompt] = txt_vec  # shape (512,)
        txt = self._text_vec_cache[prompt]
        return np.dot(self.feats_ref, txt)


@dataclass
class QAConfig:
    top_k_search: int = 5  # top frames to collect initial set
    M_keyframes: int = 8
    use_visual_analysis: bool = True  # Enable visual frame analysis
    use_context_frames: bool = True   # Use surrounding frames for context


class QAEngine:
    def __init__(self, qa_cfg: QAConfig | None = None):
        # self.kis = KISSearcher()
        from .global_searcher import GlobalSearcher
        self.kis = GlobalSearcher.get()
        self.qa_cfg = qa_cfg or QAConfig()
        # scorer requires feats per video; will set per video runtime
        self._aks_cfg = AKSConfig(
            M=self.qa_cfg.M_keyframes
        )

    # --- helper ---
    def _select_video(self, results: List[dict]):
        vids = [r["video_id"] for r in results]
        return Counter(vids).most_common(1)[0][0]

    # --- public main ---
    def answer(self, question: str) -> dict:
        # 1. translate
        en_q = translate_to_en(question)

        # 2. get candidate frames via KIS
        results = self.kis.search(en_q, self.qa_cfg.top_k_search)
        if not results:
            raise ValueError("No frame found for question")

        # 3. Enhanced visual analysis approach
        if self.qa_cfg.use_visual_analysis:
            # Use visual analysis on multiple candidate frames
            visual_result = multi_frame_qa(en_q, results)
            
            if visual_result.get("visual_analysis", False):
                # Add context frames if enabled
                if self.qa_cfg.use_context_frames:
                    video_id = visual_result["video_id"]
                    frame_idx = visual_result["frame_idx"]
                    
                    # Get nearby frames for context
                    context_frames = [frame_idx - 2, frame_idx - 1, frame_idx + 1, frame_idx + 2]
                    context_frames = [f for f in context_frames if f > 0]
                    
                    enhanced_result = visual_qa_with_context(
                        en_q, video_id, frame_idx, context_frames
                    )
                    return enhanced_result
                
                return visual_result
        
        # 4. Fallback to original AKS approach
        video_id = self._select_video(results)
        vid_mask = self.kis.metadata["video_id"] == video_id
        vid_idx_arr = np.flatnonzero(vid_mask.values)
        feats = self.kis.features[vid_idx_arr]
        timestamps = vid_idx_arr.astype(float)

        scorer = DummyScorer(feats)
        aks = AKS(scorer, self._aks_cfg)
        aks_res = aks.select(en_q, frames=[None] * len(vid_idx_arr), timestamps=timestamps, strategy="ADA")
        best_local = max(aks_res.indices, key=lambda i: aks_res.scores[i])
        global_frame_idx = vid_idx_arr[best_local]

        answer_en = answer_question(en_q)

        return {
            "video_id": video_id,
            "frame_idx": int(self.kis.metadata.iloc[global_frame_idx]["frame_idx"]),
            "answer": answer_en,
            "visual_analysis": False
        }


__all__ = ["QAEngine", "QAConfig"]
