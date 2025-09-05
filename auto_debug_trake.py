#!/usr/bin/env python3
"""
Auto Debug TRAKE
- Kiểm tra LLM backend (Ollama/OpenAI) và kết nối
- Dịch từng event và in song ngữ
- Tìm top-k cho từng event (để soi chất lượng truy vấn)
- Chạy FixedTrakeEngine (FINAL + candidates)
- Phân tích video/thời gian và tạo playlist để mở nhanh

Usage:
  python auto_debug_trake.py --query data/queries-pack-0/query-p1-5-trake.txt --top 10
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import List, Tuple

import requests

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.llm_utils import translate_to_en
from src.search_kis_fvmr_indexed import FVMRSearcher
from src.fixed_trake import FixedTrakeEngine

# Import analyzer utilities
try:
    from video_analyzer import VideoAnalyzer
except Exception:
    VideoAnalyzer = None


def check_llm_connectivity() -> dict:
    info = {
        "backend": os.environ.get("LLM_BACKEND", "ollama"),
        "ok": False,
        "detail": "",
    }
    if info["backend"].lower() == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if key and key.startswith("sk-"):
            info["ok"] = True
            info["detail"] = "OpenAI key found"
        else:
            info["detail"] = "OPENAI_API_KEY missing/invalid"
        return info

    # default: ollama
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        r = requests.get(base.rstrip("/") + "/api/tags", timeout=3)
        info["ok"] = r.status_code == 200
        info["detail"] = f"Ollama {base} status={r.status_code}"
    except Exception as e:
        info["detail"] = f"Ollama connect failed: {e}"
    return info


def parse_events(text: str) -> List[str]:
    evs: List[str] = []
    for ln in text.strip().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ":" in ln:
            evs.append(ln.split(":", 1)[1].strip())
        else:
            evs.append(ln)
    return evs


def print_topk_per_event(events: List[str], top: int = 10):
    searcher = FVMRSearcher()
    for i, ev in enumerate(events, 1):
        en = translate_to_en(ev)
        print(f"\n===== E{i} =====")
        print(f"VI: {ev}")
        print(f"EN: {en}")
        try:
            rs = searcher.search(en, top_k=top)
        except Exception as e:
            print(f"Search failed: {e}")
            continue
        for r in rs[:top]:
            print(f"{r['video_id']:<10} frame={r['frame_idx']:<6} score={r['score']:.3f}")


def run_trake(query_text: str) -> Tuple[str, List[int]]:
    engine = FixedTrakeEngine()
    video_id, frames = engine.ground(query_text)
    print(f"\nFINAL: {video_id} {frames}")
    print("Top candidates (up to 10):")
    try:
        cands = engine.ground_with_multiple_candidates(query_text, max_candidates=10)
        for i, (vid, frs) in enumerate(cands, 1):
            print(f"{i:>2}. {vid} {frs}")
    except Exception as e:
        print(f"Generate candidates failed: {e}")
    return video_id, frames


def analyze_video(query_name: str, video_id: str, frames: List[int]):
    if VideoAnalyzer is None:
        print("VideoAnalyzer not available; skip analysis.")
        return
    analyzer = VideoAnalyzer()
    # quick analysis of this video_id only
    analyzer.analyze_trake_result(query_name, video_id, frames)
    # also produce a full playlist for manual review
    try:
        analyzer.generate_video_playlist(query_name)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, help="Path to TRAKE query txt")
    ap.add_argument("--top", type=int, default=10, help="Top-k per event to print")
    args = ap.parse_args()

    qpath = Path(args.query)
    if not qpath.exists():
        print(f"Query file not found: {qpath}")
        sys.exit(1)

    print("== LLM Connectivity Check ==")
    info = check_llm_connectivity()
    print(f"Backend: {info['backend']}")
    print(f"OK: {info['ok']}")
    print(f"Detail: {info['detail']}")
    if not info["ok"]:
        print("WARNING: LLM connectivity not OK → translation quality may be poor or fallback in use.")

    text = qpath.read_text(encoding="utf-8")
    events = parse_events(text)

    print("\n== Per-Event Top-K ==")
    print_topk_per_event(events, top=args.top)

    print("\n== TRAKE Engine ==")
    video_id, frs = run_trake(text)

    print("\n== Video Analysis & Playlist ==")
    analyze_video(qpath.stem, video_id, frs)
    print("\nDone. Inspect 'video_playlist.txt' and outputs above.")


if __name__ == "__main__":
    main()
