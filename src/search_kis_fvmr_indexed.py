"""Fast Video Frame Search with Persistent Index System.
This creates a FAISS-like experience without FAISS dependency.

Usage:
1. Build index once: python -m src.search_kis_fvmr_indexed --build-index
2. Search fast: python -m src.search_kis_fvmr_indexed --query "your query"
3. Interactive mode: python -m src.search_kis_fvmr_indexed --interactive

The index is stored in indexes/ directory and persists across sessions.
"""
from __future__ import annotations

import os
import pickle
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .config import CLIP_FEAT_DIR, MAP_CSV_DIR, INDEX_DIR
    from .embedding import encode_text
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from config import CLIP_FEAT_DIR, MAP_CSV_DIR, INDEX_DIR
    from embedding import encode_text

SUBSAMPLE = int(os.getenv("SEARCH_SUBSAMPLE", "0"))  # 0 = no subsample

# Index files
FVMR_INDEX_FILE = INDEX_DIR / "fvmr_features.npy"
FVMR_META_FILE = INDEX_DIR / "fvmr_metadata.pkl"
FVMR_INFO_FILE = INDEX_DIR / "fvmr_info.json"


class FVMRIndexBuilder:
    """Builds and saves persistent index similar to FAISS."""
    
    def __init__(self):
        self.features: Optional[np.ndarray] = None
        self.metadata: Optional[pd.DataFrame] = None
        self.info: Dict[str, Any] = {}
    
    def build_index(self, force_rebuild: bool = False) -> None:
        """Build index from scratch and save to disk."""
        if not force_rebuild and self._index_exists() and self._is_index_current():
            print("[FVMR] Index is up-to-date, skipping rebuild")
            return
        
        print("[FVMR] Building persistent index...")
        start_time = time.time()
        
        feat_list: list[np.ndarray] = []
        meta_rows: list[tuple[str, int]] = []
        
        npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
        if not npy_paths:
            raise FileNotFoundError(f"No .npy feature files in {CLIP_FEAT_DIR}")
        
        # Process each video
        for npy in tqdm(npy_paths, desc="Processing videos"):
            video_id = npy.stem
            feats = np.load(npy)  # [T,512]
            
            if feats.dtype != np.float32:
                feats = feats.astype(np.float32)
            
            # Normalize features
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.clip(norms, 1e-6, None)
            
            # Subsample if requested
            if SUBSAMPLE > 0:
                idx = np.random.choice(feats.shape[0], size=min(SUBSAMPLE, feats.shape[0]), replace=False)
                feats = feats[idx]
            
            # Load frame mapping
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
        
        # Combine all features
        all_feats = np.vstack(feat_list).astype(np.float32)
        meta_df = pd.DataFrame(meta_rows, columns=["video_id", "frame_idx"])
        
        # Save index to disk
        self._save_index(all_feats, meta_df)
        
        build_time = time.time() - start_time
        print(f"[FVMR] Index built successfully in {build_time:.2f}s")
        print(f"[FVMR] Total features: {all_feats.shape[0]:,}")
        print(f"[FVMR] Feature dimension: {all_feats.shape[1]}")
    
    def _index_exists(self) -> bool:
        """Check if index files exist."""
        return (FVMR_INDEX_FILE.exists() and 
                FVMR_META_FILE.exists() and 
                FVMR_INFO_FILE.exists())
    
    def _is_index_current(self) -> bool:
        """Check if index is current (no source files changed)."""
        if not self._index_exists():
            return False
        
        try:
            with open(FVMR_INFO_FILE, 'r') as f:
                saved_info = json.load(f)
            
            # Check if any source files are newer than index
            index_time = FVMR_INDEX_FILE.stat().st_mtime
            
            npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
            for npy in npy_paths:
                if npy.stat().st_mtime > index_time:
                    return False
            
            # Check subsample setting
            if saved_info.get('subsample', 0) != SUBSAMPLE:
                return False
            
            return True
        except Exception:
            return False
    
    def _save_index(self, features: np.ndarray, metadata: pd.DataFrame) -> None:
        """Save index components to disk."""
        INDEX_DIR.mkdir(exist_ok=True)
        
        # Save features as numpy array
        np.save(FVMR_INDEX_FILE, features)
        
        # Save metadata as pickle (no extra dependencies needed)
        metadata.to_pickle(FVMR_META_FILE)
        
        # Save info
        info = {
            'total_features': int(features.shape[0]),
            'feature_dim': int(features.shape[1]),
            'subsample': SUBSAMPLE,
            'created_at': time.time(),
            'version': '1.0'
        }
        
        with open(FVMR_INFO_FILE, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"[FVMR] Index saved to {INDEX_DIR}")


class FVMRSearcher:
    """Fast searcher using persistent index."""
    
    def __init__(self, auto_build: bool = True):
        self.features: Optional[np.ndarray] = None
        self.metadata: Optional[pd.DataFrame] = None
        self.info: Dict[str, Any] = {}
        
        if auto_build:
            self._ensure_index_exists()
        
        self._load_index()
    
    def _ensure_index_exists(self) -> None:
        """Ensure index exists, build if necessary."""
        builder = FVMRIndexBuilder()
        if not builder._index_exists() or not builder._is_index_current():
            print("[FVMR] Index not found or outdated, building...")
            builder.build_index()
    
    def _load_index(self) -> None:
        """Load index from disk."""
        if not FVMR_INDEX_FILE.exists():
            raise FileNotFoundError(f"Index not found at {FVMR_INDEX_FILE}. Run with --build-index first.")
        
        print("[FVMR] Loading index from disk...")
        start_time = time.time()
        
        # Load features
        self.features = np.load(FVMR_INDEX_FILE)
        
        # Load metadata
        self.metadata = pd.read_pickle(FVMR_META_FILE)
        
        # Load info
        with open(FVMR_INFO_FILE, 'r') as f:
            self.info = json.load(f)
        
        load_time = time.time() - start_time
        print(f"[FVMR] Index loaded in {load_time:.2f}s")
        print(f"[FVMR] Ready! {self.info['total_features']:,} features available")
    
    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search for similar frames."""
        if self.features is None:
            raise RuntimeError("Index not loaded")
        
        # Encode query
        query_vec = encode_text([query])[0]  # [512]
        
        # Compute similarities
        similarities = np.dot(self.features, query_vec)  # [N]
        
        # Get top results
        top_indices = np.argpartition(-similarities, top_k)[:top_k]
        top_scores = similarities[top_indices]
        
        # Sort by score
        sorted_idx = np.argsort(-top_scores)
        top_indices = top_indices[sorted_idx]
        top_scores = top_scores[sorted_idx]
        
        # Build results
        results = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
            row = self.metadata.iloc[idx]
            results.append({
                "rank": rank,
                "video_id": row["video_id"],
                "frame_idx": int(row["frame_idx"]),
                "score": float(score),
            })
        
        return results
    
    def search_multi(self, queries: list[str], top_k: int = 10) -> list[dict]:
        """Search with multiple queries."""
        if self.features is None:
            raise RuntimeError("Index not loaded")
        
        # Encode all queries
        query_vecs = encode_text(queries)  # [Q,512]
        
        # Compute similarities for all queries
        similarities = np.dot(self.features, query_vecs.T)  # [N,Q]
        max_similarities = similarities.max(axis=1)  # [N]
        
        # Get top results
        top_indices = np.argpartition(-max_similarities, top_k)[:top_k]
        top_scores = max_similarities[top_indices]
        
        # Sort by score
        sorted_idx = np.argsort(-top_scores)
        top_indices = top_indices[sorted_idx]
        top_scores = top_scores[sorted_idx]
        
        # Build results
        results = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
            row = self.metadata.iloc[idx]
            results.append({
                "rank": rank,
                "video_id": row["video_id"],
                "frame_idx": int(row["frame_idx"]),
                "score": float(score),
            })
        
        return results
    
    def get_stats(self) -> dict:
        """Get index statistics."""
        return {
            'total_features': self.info.get('total_features', 0),
            'feature_dim': self.info.get('feature_dim', 0),
            'index_size_mb': FVMR_INDEX_FILE.stat().st_size / (1024*1024) if FVMR_INDEX_FILE.exists() else 0,
            'created_at': self.info.get('created_at', 0),
        }


# CLI interface
if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description="Fast Video Frame Search with Persistent Index")
    parser.add_argument("--build-index", action="store_true", help="Build index from features")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild even if current")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--top", type=int, default=5, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive search mode")
    parser.add_argument("--stats", action="store_true", help="Show index statistics")
    
    args = parser.parse_args()
    
    if args.build_index:
        builder = FVMRIndexBuilder()
        builder.build_index(force_rebuild=args.force_rebuild)
        print("[FVMR] Index build completed!")
        sys.exit(0)
    
    if args.stats:
        try:
            searcher = FVMRSearcher(auto_build=False)
            stats = searcher.get_stats()
            print(f"Index Statistics:")
            print(f"  Total features: {stats['total_features']:,}")
            print(f"  Feature dimension: {stats['feature_dim']}")
            print(f"  Index size: {stats['index_size_mb']:.1f} MB")
            if stats['created_at']:
                import datetime
                created = datetime.datetime.fromtimestamp(stats['created_at'])
                print(f"  Created: {created.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception as e:
            print(f"Error: {e}")
        sys.exit(0)
    
    if not args.query and not args.interactive:
        parser.print_help()
        sys.exit(1)
    
    # Initialize searcher
    searcher = FVMRSearcher()
    
    if args.interactive:
        print("\n=== Interactive Video Search ===")
        print("Type your queries (empty line to exit):")
        print(f"Index loaded: {searcher.get_stats()['total_features']:,} features ready\n")
        
        while True:
            try:
                query = input("🔍 Query: ").strip()
                if not query:
                    break
                
                start_time = time.time()
                results = searcher.search(query, args.top)
                search_time = (time.time() - start_time) * 1000
                
                print(f"\n📊 Found {len(results)} results in {search_time:.1f}ms:")
                for r in results:
                    print(f"  {r['rank']}. 🎬 {r['video_id']} frame {r['frame_idx']} (score: {r['score']:.4f})")
                print()
                
            except KeyboardInterrupt:
                break
        
        print("👋 Goodbye!")
    
    elif args.query:
        # Single query mode
        start_time = time.time()
        results = searcher.search(args.query, args.top)
        search_time = (time.time() - start_time) * 1000
        
        print(f"Search completed in {search_time:.1f}ms")
        df = pd.DataFrame(results)
        df.to_csv(sys.stdout, index=False)
