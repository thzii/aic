# """CLI tool: search Known-Item (KIS) using text query.
# Example:
#     python -m src.search_kis --query "a person opening a laptop" --top 5
# Outputs CSV to stdout columns: rank, video_id, frame_idx, score
# """
# from __future__ import annotations

# import argparse
# import sys
# from pathlib import Path

# import faiss
# import numpy as np
# import pandas as pd

# from .config import FAISS_INDEX_FILE, METADATA_FILE
# from .embedding import encode_text
# 

# class KISSearcher:
#     def __init__(self):
#         if not FAISS_INDEX_FILE.exists() or not METADATA_FILE.exists():
#             raise FileNotFoundError(
#                 "Index or metadata file not found. Run 'python -m src.build_index' first." )

#         self.index = faiss.read_index(str(FAISS_INDEX_FILE))
#         self.meta = pd.read_parquet(METADATA_FILE)
#         if len(self.meta) != self.index.ntotal:
#             raise ValueError("Metadata rows and index vectors mismatch.")

#     def _build_results(self, idxs: np.ndarray, scores: np.ndarray, top_k: int):
#         """Helper to turn FAISS raw outputs → result dict list."""
#         pairs = [(int(i), float(s)) for i, s in zip(idxs, scores) if i >= 0]
#         # sort by score desc and keep top_k
#         pairs.sort(key=lambda x: x[1], reverse=True)
#         pairs = pairs[:top_k]
#         results = []
#         for rank, (i, s) in enumerate(pairs, start=1):
#             row = self.meta.iloc[i]
#             results.append(
#                 {
#                     "rank": rank,
#                     "video_id": row["video_id"],
#                     "frame_idx": int(row["frame_idx"]),
#                     "score": s,
#                 }
#             )
#         return results

#     def search(self, query: str, top_k: int = 10):
#         """Single-query search (backward compatible)."""
#         qvec = encode_text(query)[0].reshape(1, -1)
#         scores, idxs = self.index.search(np.ascontiguousarray(qvec), top_k)
#         return self._build_results(idxs[0], scores[0], top_k)

#     def search_multi(self, queries: list[str], top_k: int = 10):
#         """Search with multiple query variants and merge by max score."""
#         vecs = encode_text(queries)
#         scores, idxs = self.index.search(np.ascontiguousarray(vecs), top_k)
#         # merge by taking max score per vector id
#         best_scores: dict[int, float] = {}
#         for q_scores, q_idxs in zip(scores, idxs):
#             for i, s in zip(q_idxs, q_scores):
#                 if i < 0:
#                     continue
#                 if i not in best_scores or s > best_scores[i]:
#                     best_scores[i] = float(s)
#         # convert to arrays for helper
#         merged = sorted(best_scores.items(), key=lambda x: x[1], reverse=True)
#         merged_idxs = np.array([p[0] for p in merged], dtype=np.int64)
#         merged_scores = np.array([p[1] for p in merged], dtype=np.float32)
#         return self._build_results(merged_idxs, merged_scores, top_k)


# def main(argv: list[str] | None = None):
#     parser = argparse.ArgumentParser(description="KIS text search CLI")
#     parser.add_argument("--query", required=True, help="Text query")
#     parser.add_argument("--top", type=int, default=5, help="Top-K results to show")
#     parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path")
#     args = parser.parse_args(args=argv)

#     searcher = KISSearcher()

#     results = searcher.search(args.query, args.top)

#     df = pd.DataFrame(results)
#     if args.output:
#         df.to_csv(args.output, index=False)
#     else:
#         df.to_csv(sys.stdout, index=False)


# if __name__ == "__main__":
#     main()

"""CLI tool: search Known-Item (KIS) using text query.
Example:
    python -m src.search_kis --query "a person opening a laptop" --top 5
Outputs CSV to stdout columns: rank, video_id, frame_idx, score
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from .config import FAISS_INDEX_FILE, METADATA_FILE
from .embedding import encode_text


class KISSearcher:
    def __init__(self):
        if not FAISS_INDEX_FILE.exists() or not METADATA_FILE.exists():
            raise FileNotFoundError(
                "Index or metadata file not found. Run 'python -m src.build_index' first." )

        self.index = faiss.read_index(str(FAISS_INDEX_FILE))
        self.meta = pd.read_parquet(METADATA_FILE)
        if len(self.meta) != self.index.ntotal:
            raise ValueError("Metadata rows and index vectors mismatch.")

    def _build_results(self, idxs: np.ndarray, scores: np.ndarray, top_k: int):
        """Helper to turn FAISS raw outputs → result dict list."""
        pairs = [(int(i), float(s)) for i, s in zip(idxs, scores) if i >= 0]
        # sort by score desc and keep top_k
        pairs.sort(key=lambda x: x[1], reverse=True)
        pairs = pairs[:top_k]
        results = []
        for rank, (i, s) in enumerate(pairs, start=1):
            row = self.meta.iloc[i]
            results.append(
                {
                    "rank": rank,
                    "video_id": row["video_id"],
                    "frame_idx": int(row["frame_idx"]),
                    "score": s,
                }
            )
        return results

    def search(self, query: str, top_k: int = 10):
        """Single-query search (backward compatible)."""
        qvec = encode_text(query)[0].reshape(1, -1)
        scores, idxs = self.index.search(np.ascontiguousarray(qvec), top_k)
        return self._build_results(idxs[0], scores[0], top_k)

    def search_multi(self, queries: list[str], top_k: int = 10):
        """Search with multiple query variants and merge by max score."""
        vecs = encode_text(queries)
        scores, idxs = self.index.search(np.ascontiguousarray(vecs), top_k)
        # merge by taking max score per vector id
        best_scores: dict[int, float] = {}
        for q_scores, q_idxs in zip(scores, idxs):
            for i, s in zip(q_idxs, q_scores):
                if i < 0:
                    continue
                if i not in best_scores or s > best_scores[i]:
                    best_scores[i] = float(s)
        # convert to arrays for helper
        merged = sorted(best_scores.items(), key=lambda x: x[1], reverse=True)
        merged_idxs = np.array([p[0] for p in merged], dtype=np.int64)
        merged_scores = np.array([p[1] for p in merged], dtype=np.float32)
        return self._build_results(merged_idxs, merged_scores, top_k)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="KIS text search CLI")
    parser.add_argument("--query", required=True, help="Text query")
    parser.add_argument("--top", type=int, default=5, help="Top-K results to show")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args(args=argv)

    searcher = KISSearcher()

    results = searcher.search(args.query, args.top)

    df = pd.DataFrame(results)
    if args.output:
        df.to_csv(args.output, index=False)
    else:
        df.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
