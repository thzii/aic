# """Script to build FAISS index from pre-computed CLIP frame features.
# Run once offline:
#     python -m src.build_index
# This will create:
#     indexes/clip_frame.index  - FAISS index (Inner Product)
#     indexes/clip_frame_meta.parquet - Parquet table with [idx, video_id, frame_idx]
# """
# from __future__ import annotations

# import faiss
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# from pathlib import Path

# from .config import CLIP_FEAT_DIR, MAP_CSV_DIR, FAISS_INDEX_FILE, METADATA_FILE


# def load_features_and_meta():
#     """Load all .npy features together with metadata (video_id, frame_idx)."""
#     feature_list: list[np.ndarray] = []
#     meta_rows: list[tuple[str, int]] = []

#     npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
#     if not npy_paths:
#         raise FileNotFoundError(f"No .npy files found in {CLIP_FEAT_DIR}")

#     for npy_path in tqdm(npy_paths, desc="Loading features"):
#         video_id = npy_path.stem  # e.g., L21_V001
#         feats = np.load(npy_path)  # shape (N, 512)
#         # Ensure float32 and normalized
#         if feats.dtype != np.float32:
#             feats = feats.astype(np.float32)
#         # Normalize (just in case)
#         norms = np.linalg.norm(feats, axis=1, keepdims=True)
#         feats = feats / np.clip(norms, 1e-6, None)

#         # Load corresponding csv mapping to get frame_idx
#         csv_path = MAP_CSV_DIR / f"{video_id}.csv"
#         if not csv_path.exists():
#             raise FileNotFoundError(csv_path)
#         df_map = pd.read_csv(csv_path)
#         frame_idxs = df_map["frame_idx"].values
#         if len(frame_idxs) != feats.shape[0]:
#             raise ValueError(f"Mismatch between features and csv rows for {video_id}")

#         feature_list.append(feats)
#         meta_rows.extend([(video_id, int(fidx)) for fidx in frame_idxs])

#     all_feats = np.vstack(feature_list)
#     meta = pd.DataFrame(meta_rows, columns=["video_id", "frame_idx"])
#     return all_feats, meta


# def build_faiss_index(features: np.ndarray) -> faiss.Index:
#     # dim = features.shape[1]
#     # index = faiss.IndexIVFPQ(dim)  # inner product, assume unit-normalized
#     # index.add(features)
#     # return index

#     dim = features.shape[1]
    
#     # # Option 1: IVF-PQ (cân bằng speed/accuracy)
#     # nlist = int(np.sqrt(features.shape[0]))  # số clusters
#     # m = 32  # số sub-vectors cho PQ
#     # index = faiss.IndexIVFPQ(
#     #     faiss.IndexFlatIP(dim), 
#     #     dim, 
#     #     nlist, 
#     #     m, 
#     #     8  # bits per sub-quantizer
#     # )
    
#     # # Train index
#     # index.train(features)
#     # index.add(features)
#     # index.nprobe = 10  # số clusters để search
    
#     # return index
    
#     # Option 2: HNSW (tốc độ cao nhất)
#     index = faiss.IndexHNSWFlat(dim, 32)
#     index.hnsw.efConstruction = 200
#     index.add(features)
#     index.hnsw.efSearch = 50
#     return index

# # Dùng ScaNN (Google) - nhanh hơn FAISS
# import scann

# def build_scann_index(features: np.ndarray):
#     searcher = scann.scann_ops_pybind.builder(
#         features, 
#         10,  # số neighbors
#         "dot_product"
#     ).tree(
#         num_leaves=2000,
#         num_leaves_to_search=100,
#         training_sample_size=250000
#     ).score_ah(
#         2,  # anisotropic quantization
#         0.2  # reordering fraction
#     ).reorder(100).build()
    
#     return searcher


# def main():
#     features, meta = load_features_and_meta()
#     print(f"Loaded {features.shape[0]:,} features of dim {features.shape[1]}")

#     # index = build_faiss_index(features)
#     index = build_scann_index(features)

#     # Save
#     # faiss.write_index(index, str(FAISS_INDEX_FILE))
#     index.serialize(str(FAISS_INDEX_FILE))


#     meta.to_parquet(METADATA_FILE, index=False)
#     print(f"Saved FAISS index to {FAISS_INDEX_FILE.relative_to(Path.cwd())}")
#     print(f"Saved metadata to {METADATA_FILE.relative_to(Path.cwd())}")


# if __name__ == "__main__":
#     main()

"""Script to build FAISS index from pre-computed CLIP frame features.
Run once offline:
    python -m src.build_index
This will create:
    indexes/clip_frame.index  - FAISS index (Inner Product)
    indexes/clip_frame_meta.parquet - Parquet table with [idx, video_id, frame_idx]
"""
from __future__ import annotations

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import shutil

from .config import CLIP_FEAT_DIR, MAP_CSV_DIR, FAISS_INDEX_FILE, METADATA_FILE, INDEX_DIR


def load_features_and_meta():
    """Load all .npy features together with metadata (video_id, frame_idx)."""
    feature_list: list[np.ndarray] = []
    meta_rows: list[tuple[str, int]] = []

    npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
    if not npy_paths:
        raise FileNotFoundError(f"No .npy files found in {CLIP_FEAT_DIR}")

    for npy_path in tqdm(npy_paths, desc="Loading features"):
        video_id = npy_path.stem  # e.g., L21_V001
        feats = np.load(npy_path)  # shape (N, 512)
        # Ensure float32 and normalized
        if feats.dtype != np.float32:
            feats = feats.astype(np.float32)
        # Normalize (just in case)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        feats = feats / np.clip(norms, 1e-6, None)

        # Load corresponding csv mapping to get frame_idx
        csv_path = MAP_CSV_DIR / f"{video_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        df_map = pd.read_csv(csv_path)
        frame_idxs = df_map["frame_idx"].values
        if len(frame_idxs) != feats.shape[0]:
            raise ValueError(f"Mismatch between features and csv rows for {video_id}")

        feature_list.append(feats)
        meta_rows.extend([(video_id, int(fidx)) for fidx in frame_idxs])

    all_feats = np.vstack(feature_list)
    meta = pd.DataFrame(meta_rows, columns=["video_id", "frame_idx"])
    return all_feats, meta


def build_faiss_index(features: np.ndarray) -> faiss.Index:
    """Build optimized FAISS index"""
    dim = features.shape[1]
    n_samples = features.shape[0]
    
    # Choose index type based on dataset size
    if n_samples < 10000:
        # Small dataset: use flat index
        print("Using IndexFlatIP for small dataset")
        index = faiss.IndexFlatIP(dim)
        index.add(features)
        
    elif n_samples < 100000:
        # Medium dataset: use HNSW
        print("Using IndexHNSWFlat for medium dataset")
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.add(features)
        index.hnsw.efSearch = 50
        
    else:
        # Large dataset: use IVF-PQ
        print("Using IndexIVFPQ for large dataset")
        nlist = min(int(np.sqrt(n_samples)), 1024)  # số clusters
        m = 32 if dim >= 256 else 16  # số sub-vectors cho PQ
        
        # Create quantizer
        quantizer = faiss.IndexFlatIP(dim)
        
        # Create IVF-PQ index
        index = faiss.IndexIVFPQ(
            quantizer, 
            dim, 
            nlist, 
            m, 
            8  # bits per sub-quantizer
        )
        
        # Train index
        print(f"Training index with {n_samples} samples...")
        index.train(features)
        
        # Add vectors
        print("Adding vectors to index...")
        index.add(features)
        
        # Set search parameters
        index.nprobe = min(nlist // 10, 32)  # số clusters để search
    
    return index


def build_scann_index(features: np.ndarray):
    """Build ScaNN index (Google's fast similarity search)"""
    try:
        import scann
    except ImportError:
        print("ScaNN not installed. Install with: pip install scann")
        return None
    
    n_samples = features.shape[0]
    
    # Adjust parameters based on dataset size
    num_leaves = min(2000, n_samples // 10)
    num_leaves_to_search = min(100, num_leaves // 20)
    training_sample_size = min(250000, n_samples)
    
    print(f"Building ScaNN index with {n_samples} samples...")
    print(f"Parameters: num_leaves={num_leaves}, num_leaves_to_search={num_leaves_to_search}")
    
    searcher = scann.scann_ops_pybind.builder(
        features, 
        10,  # số neighbors
        "dot_product"
    ).tree(
        num_leaves=num_leaves,
        num_leaves_to_search=num_leaves_to_search,
        training_sample_size=training_sample_size
    ).score_ah(
        2,  # anisotropic quantization
        0.2  # reordering fraction  
    ).reorder(100).build()
    
    return searcher


def main(use_scann: bool = False):
    """
    Main function to build index
    Args:
        use_scann: If True, use ScaNN; otherwise use FAISS
    """
    features, meta = load_features_and_meta()
    print(f"Loaded {features.shape[0]:,} features of dim {features.shape[1]}")

    if use_scann:
        # Build ScaNN index
        index = build_scann_index(features)
        
        if index is not None:
            # ScaNN needs to serialize to a directory
            scann_dir = INDEX_DIR / "scann_index"
            
            # Remove old index if exists
            if scann_dir.exists():
                shutil.rmtree(scann_dir)
            
            # Create directory and serialize
            scann_dir.mkdir(exist_ok=True, parents=True)
            index.serialize(str(scann_dir))
            print(f"Saved ScaNN index to {scann_dir.relative_to(Path.cwd())}")
            
            # Save index type indicator
            with open(INDEX_DIR / "index_type.txt", "w") as f:
                f.write("scann")
    else:
        # Build FAISS index
        index = build_faiss_index(features)
        
        # Save FAISS index
        faiss.write_index(index, str(FAISS_INDEX_FILE))
        print(f"Saved FAISS index to {FAISS_INDEX_FILE.relative_to(Path.cwd())}")
        
        # Save index type indicator
        with open(INDEX_DIR / "index_type.txt", "w") as f:
            f.write("faiss")
    
    # Save metadata (common for both)
    try:
        meta.to_parquet(METADATA_FILE, index=False)
        print(f"Saved metadata to {METADATA_FILE.relative_to(Path.cwd())}")
    except ImportError:
        # Fallback to CSV if parquet fails
        csv_file = METADATA_FILE.with_suffix('.csv')
        meta.to_csv(csv_file, index=False)
        print(f"Saved metadata to {csv_file.relative_to(Path.cwd())} (CSV fallback)")
    
    # Print statistics
    print("\nIndex Statistics:")
    print(f"- Total vectors: {features.shape[0]:,}")
    print(f"- Vector dimension: {features.shape[1]}")
    print(f"- Unique videos: {meta['video_id'].nunique()}")
    print(f"- Avg frames per video: {len(meta) / meta['video_id'].nunique():.1f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Build search index")
    parser.add_argument(
        "--use-scann", 
        action="store_true", 
        help="Use ScaNN instead of FAISS"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild even if index exists"
    )
    
    args = parser.parse_args()
    
    # Check if index already exists
    if not args.force_rebuild:
        if FAISS_INDEX_FILE.exists() or (INDEX_DIR / "scann_index").exists():
            print("Index already exists. Use --force-rebuild to rebuild.")
            print("Existing files:")
            if FAISS_INDEX_FILE.exists():
                print(f"  - {FAISS_INDEX_FILE}")
            if (INDEX_DIR / "scann_index").exists():
                print(f"  - {INDEX_DIR / 'scann_index'}")
            if METADATA_FILE.exists():
                print(f"  - {METADATA_FILE}")
            exit(0)
    
    main(use_scann=args.use_scann)
