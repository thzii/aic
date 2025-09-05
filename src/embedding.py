"""Utility functions for computing text embeddings using CLIP.
Only supports text→embedding because visual features are pre-computed.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

from .config import CLIP_MODEL_NAME

# Lazy global objects
_tokenizer: CLIPTokenizer | None = None
_model: CLIPModel | None = None
_device: torch.device | None = None


def _load_model() -> None:
    global _tokenizer, _model, _device
    if _model is not None:
        return
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
    _model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(_device)
    _model.eval()


def encode_text(texts: list[str] | str) -> np.ndarray:
    """Encode a list of texts to L2-normalized 512-d vectors (float32)."""
    if isinstance(texts, str):
        texts = [texts]
    _load_model()
    assert _tokenizer is not None and _model is not None and _device is not None

    with torch.no_grad():
        inputs = _tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(_device)
        text_emb = _model.get_text_features(**inputs)
        # Normalize to unit length
        text_emb = torch.nn.functional.normalize(text_emb, p=2, dim=-1)
    return text_emb.cpu().numpy().astype(np.float32)


__all__ = ["encode_text"]
