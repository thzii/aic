"""Fast text→video frame search without FAISS using raw dot-product.
Inspired by Fast Video Moment Retrieval (FVMR) idea: keep *p* branch (fast dot product).
We treat each clip/frame as a "moment" (length=1) and store its CLIP feature in memory.

This keeps latency extremely low for small–medium datasets (<100k clips)
without the hassle of building FAISS/ScaNN indices.

Supports caching features to disk for faster subsequent loads.
Env var SEARCH_SUBSAMPLE can be used to randomly subsample frames for debugging.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
import hashlib
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .config import CLIP_FEAT_DIR, MAP_CSV_DIR
    from .embedding import encode_text
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from config import CLIP_FEAT_DIR, MAP_CSV_DIR
    from embedding import encode_text

SUBSAMPLE = int(os.getenv("SEARCH_SUBSAMPLE", "0"))  # 0 = no subsample
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)


def _get_cache_key() -> str:
    """Generate cache key based on feature files and subsample setting."""
    npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
    if not npy_paths:
        raise FileNotFoundError(f"No .npy feature files in {CLIP_FEAT_DIR}")
    
    # Create hash from file paths, modification times, and subsample setting
    hash_input = f"{SUBSAMPLE}|"
    for npy in npy_paths:
        hash_input += f"{npy.name}:{npy.stat().st_mtime}|"
    
    return hashlib.md5(hash_input.encode()).hexdigest()[:16]


def _save_cache(feats: np.ndarray, meta: pd.DataFrame, cache_key: str) -> None:
    """Save features and metadata to cache."""
    cache_file = CACHE_DIR / f"fvmr_cache_{cache_key}.pkl"
    with open(cache_file, 'wb') as f:
        pickle.dump({'feats': feats, 'meta': meta}, f)
    print(f"[FVMR] Saved cache to {cache_file}")


def _load_cache(cache_key: str) -> Optional[Tuple[np.ndarray, pd.DataFrame]]:
    """Load features and metadata from cache if exists."""
    cache_file = CACHE_DIR / f"fvmr_cache_{cache_key}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            print(f"[FVMR] Loaded from cache: {data['feats'].shape[0]:,} features")
            return data['feats'], data['meta']
        except Exception as e:
            print(f"[FVMR] Cache corrupted, will rebuild: {e}")
            cache_file.unlink(missing_ok=True)
    return None


def _load_features_and_meta() -> Tuple[np.ndarray, pd.DataFrame]:
    """Load features with caching support."""
    cache_key = _get_cache_key()
    
    # Try to load from cache first
    cached = _load_cache(cache_key)
    if cached is not None:
        return cached
    
    print("[FVMR] Building features from scratch...")
    feat_list: list[np.ndarray] = []
    meta_rows: list[tuple[str, int]] = []

    npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
    if not npy_paths:
        raise FileNotFoundError(f"No .npy feature files in {CLIP_FEAT_DIR}")

    for npy in tqdm(npy_paths, desc="Loading features for FVMRSearch"):
        video_id = npy.stem
        feats = np.load(npy)  # [T,512]
        if feats.dtype != np.float32:
            feats = feats.astype(np.float32)
        # normalize
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        feats = feats / np.clip(norms, 1e-6, None)

        # subsample if requested (for dev speed)
        if SUBSAMPLE > 0:
            idx = np.random.choice(feats.shape[0], size=min(SUBSAMPLE, feats.shape[0]), replace=False)
            feats = feats[idx]

        # frame idx mapping
        csv_path = MAP_CSV_DIR / f"{video_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        df_map = pd.read_csv(csv_path)
        frame_idxs = df_map["frame_idx"].values
        if SUBSAMPLE > 0:
            frame_idxs = frame_idxs[idx]
        if len(frame_idxs) != feats.shape[0]:
            raise ValueError(f"Mismatch feats–csv for {video_id}")

        feat_list.append(feats)
        meta_rows.extend([(video_id, int(fidx)) for fidx in frame_idxs])

    all_feats = np.vstack(feat_list).astype(np.float32)  # [N,512]
    meta_df = pd.DataFrame(meta_rows, columns=["video_id", "frame_idx"])
    
    # Save to cache for next time
    _save_cache(all_feats, meta_df, cache_key)
    
    return all_feats, meta_df


class KISSearcher:
    """Drop-in replacement using in-memory dot-product search with caching."""
    
    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._initialized:
            self.feats, self.meta = _load_features_and_meta()
            self.ntotal = self.feats.shape[0]
            print(f"[FVMR] Ready! {self.ntotal:,} clip features in memory (dim={self.feats.shape[1]})")
            self._initialized = True
        else:
            print(f"[FVMR] Using cached searcher with {self.ntotal:,} features")

    # ---------- helpers ----------
    def _build_results(self, idxs: np.ndarray, scores: np.ndarray, top_k: int):
        pairs = [(int(i), float(s)) for i, s in zip(idxs, scores) if i >= 0]
        pairs.sort(key=lambda x: x[1], reverse=True)
        pairs = pairs[:top_k]
        res = []
        for rank, (i, s) in enumerate(pairs, 1):
            row = self.meta.iloc[i]
            res.append({
                "rank": rank,
                "video_id": row["video_id"],
                "frame_idx": int(row["frame_idx"]),
                "score": s,
            })
        return res

    # ---------- core search ----------
    def _query_vec(self, query: str | list[str]):
        vecs = encode_text(query)
        return vecs  # already L2-normed float32

    def search(self, query: str, top_k: int = 10):
        q = self._query_vec([query])[0]  # [512]
        sims = np.dot(self.feats, q)  # [N]
        idxs = np.argpartition(-sims, top_k)[:top_k]
        return self._build_results(idxs, sims[idxs], top_k)

    def search_multi(self, queries: list[str], top_k: int = 10):
        vecs = self._query_vec(queries)  # [Q,512]
        sims = np.dot(self.feats, vecs.T)  # [N,Q]
        sim_max = sims.max(axis=1)        # [N]
        idxs = np.argpartition(-sim_max, top_k)[:top_k]
        return self._build_results(idxs, sim_max[idxs], top_k)
    
    @classmethod
    def clear_cache(cls):
        """Clear the singleton instance to force reload."""
        cls._instance = None
        cls._initialized = False


# CLI interface with persistent searcher
if __name__ == "__main__":
    import argparse, sys
    
    parser = argparse.ArgumentParser(description="Fast Video Frame Search")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--top", type=int, default=5, help="Number of results")
    parser.add_argument("--clear-cache", action="store_true", help="Clear cache and rebuild")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    
    args = parser.parse_args()
    
    # Clear cache if requested
    if args.clear_cache:
        import shutil
        if CACHE_DIR.exists():
            shutil.rmtree(CACHE_DIR)
            CACHE_DIR.mkdir(exist_ok=True)
            print("[FVMR] Cache cleared")
    
    # Initialize searcher once
    searcher = KISSearcher()
    
    if args.interactive:
        print("\n=== Interactive Search Mode ===")
        print("Type your queries (empty line to exit):\n")
        
        while True:
            try:
                query = input("Query: ").strip()
                if not query:
                    break
                    
                res = searcher.search(query, args.top)
                print("\nResults:")
                for r in res:
                    print(f"  {r['rank']}. {r['video_id']} frame {r['frame_idx']} (score: {r['score']:.4f})")
                print()
                
            except KeyboardInterrupt:
                break
        
        print("Goodbye!")
    else:
        # Single query mode
        res = searcher.search(args.query, args.top)
        pd.DataFrame(res).to_csv(sys.stdout, index=False)
