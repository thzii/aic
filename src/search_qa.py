"""CLI tool for Q&A task.
Steps:
1. Use text query (question itself or separate --query param) to locate candidate frame(s)
2. Use LLM to answer the question (answer_question)
3. Output: video_id, frame_idx, answer
Example:
    python -m src.search_qa --question "Trong video quay cảnh bữa tiệc, người phụ nữ mặc váy đỏ đang cầm ly màu gì?" --top 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .search_kis import KISSearcher
from .llm_utils import answer_question


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Q&A search CLI")
    parser.add_argument("--question", required=True, help="Question in natural language")
    parser.add_argument("--top", type=int, default=5, help="Top-K frames to consider")
    parser.add_argument("--output", type=Path, default=None, help="CSV output path")
    args = parser.parse_args(args=argv)

    kis = KISSearcher()
    # For simplicity use question as query (could parse separately)
    results = kis.search(args.question, args.top)

    if not results:
        print("No frame found", file=sys.stderr)
        sys.exit(1)

    # Take the best frame for answer generation
    best = results[0]
    answer = answer_question(args.question)
    row = {
        "video_id": best["video_id"],
        "frame_idx": best["frame_idx"],
        "answer": answer,
    }
    if args.output:
        pd.DataFrame([row]).to_csv(args.output, index=False)
    else:
        print(f"{row['video_id']},{row['frame_idx']},{row['answer']}")


if __name__ == "__main__":
    main()
