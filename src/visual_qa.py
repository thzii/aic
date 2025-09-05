"""Visual Question Answering with frame content analysis.
Enhanced QA pipeline that analyzes actual frame images using vision models.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Dict, Optional
import base64
import io

import numpy as np
from PIL import Image

from .config import KEYFRAME_DIR
from .llm_utils import _get_client


def load_frame_image(video_id: str, frame_idx: int) -> Optional[Image.Image]:
    """Load actual keyframe image from disk."""
    frame_path = KEYFRAME_DIR / video_id / f"{frame_idx:03d}.jpg"
    if frame_path.exists():
        return Image.open(frame_path)
    return None


def encode_image_base64(image: Image.Image) -> str:
    """Encode PIL Image to base64 string for LLM."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


def analyze_frame_content(image: Image.Image, question: str) -> str:
    """Analyze frame content using vision-language model."""
    try:
        client = _get_client()
        
        # Encode image
        image_b64 = encode_image_base64(image)
        
        # Vision analysis prompt
        system_prompt = (
            "You are a visual analysis expert. Analyze the image carefully and answer "
            "the question based on what you can see in the frame. Be specific and accurate."
        )
        
        response = client.chat.completions.create(
            model="gpt-4o",  # Vision-capable model
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": f"Question: {question}"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                        }
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=150
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Vision analysis failed: {e}")
        # Fallback to text-only analysis
        from .llm_utils import answer_question
        return answer_question(question)


def visual_qa_with_context(question: str, video_id: str, frame_idx: int, 
                          context_frames: List[int] = None) -> Dict:
    """Enhanced QA with visual context from multiple frames."""
    
    # Load primary frame
    primary_image = load_frame_image(video_id, frame_idx)
    if primary_image is None:
        # Fallback to text-only
        from .llm_utils import answer_question
        return {
            "video_id": video_id,
            "frame_idx": frame_idx,
            "answer": answer_question(question),
            "visual_analysis": False
        }
    
    # Analyze primary frame
    primary_answer = analyze_frame_content(primary_image, question)
    
    # Optional: analyze context frames for better understanding
    context_info = ""
    if context_frames:
        context_analyses = []
        for ctx_frame in context_frames[:3]:  # Limit to 3 context frames
            ctx_image = load_frame_image(video_id, ctx_frame)
            if ctx_image:
                ctx_analysis = analyze_frame_content(
                    ctx_image, 
                    f"Describe what's happening in this frame related to: {question}"
                )
                context_analyses.append(f"Frame {ctx_frame}: {ctx_analysis}")
        
        if context_analyses:
            context_info = " Context: " + " | ".join(context_analyses)
    
    # Combine primary answer with context
    final_answer = primary_answer + context_info
    
    return {
        "video_id": video_id,
        "frame_idx": frame_idx,
        "answer": final_answer,
        "visual_analysis": True,
        "context_frames": context_frames or []
    }


def multi_frame_qa(question: str, candidate_frames: List[Dict]) -> Dict:
    """Analyze multiple candidate frames and select best answer."""
    
    best_answer = None
    best_score = -1
    best_frame = None
    
    for frame_data in candidate_frames[:5]:  # Analyze top 5 candidates
        video_id = frame_data["video_id"]
        frame_idx = frame_data["frame_idx"]
        
        image = load_frame_image(video_id, frame_idx)
        if image is None:
            continue
            
        # Analyze this frame
        answer = analyze_frame_content(image, question)
        
        # Simple scoring based on answer length and confidence indicators
        score = len(answer.split()) * frame_data.get("score", 0.5)
        
        if score > best_score:
            best_score = score
            best_answer = answer
            best_frame = frame_data
    
    if best_frame is None:
        # Fallback
        from .llm_utils import answer_question
        return {
            "video_id": candidate_frames[0]["video_id"],
            "frame_idx": candidate_frames[0]["frame_idx"],
            "answer": answer_question(question),
            "visual_analysis": False
        }
    
    return {
        "video_id": best_frame["video_id"],
        "frame_idx": best_frame["frame_idx"],
        "answer": best_answer,
        "visual_analysis": True,
        "analysis_score": best_score
    }


__all__ = [
    "load_frame_image", 
    "analyze_frame_content", 
    "visual_qa_with_context",
    "multi_frame_qa"
]
