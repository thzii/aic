"""Generate CSV outputs for a query pack directory and zip for Codabench.

Example:
    python -m src.generate_submission --queries data/queries-pack-0 --out team_round1.zip

This will:
1. Read all `*.txt` files inside the queries directory.
2. Run the corresponding pipeline (KIS / QA / TRAKE) depending on filename suffix.
3. Save CSVs in `submission/` with required naming (`query-1-kis.csv` ...).
4. Create a zip containing the `submission/` folder using `pack_submission.py`.

NOTE: Baseline implementation – returns only *one* prediction per query.
Extend TOP_N to output multiple rows if desired (max 100 lines allowed by rules).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .search_kis_fvmr_indexed import FVMRSearcher
from .qa_pipeline import QAEngine
from .trake_pipeline import TrakeEngine
from .multi_criteria_qa import MultiCriteriaQAEngine
from .fixed_trake import FixedTrakeEngine


SUFFIX_TASK = {
    "kis": "kis",
    "qa": "qa",
    "trake": "trake",
}


def _detect_task(fname: str) -> str:
    for suf in SUFFIX_TASK:
        if fname.endswith(f"-{suf}"):
            return SUFFIX_TASK[suf]
    raise ValueError(f"Cannot infer task from filename: {fname}")


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def generate(queries_dir: Path, sub_dir: Path, zip_path: Path, top: int = 100):
    # Initialise engines once
    kis_searcher = FVMRSearcher()
    qa_engine = QAEngine()
    trake_engine = TrakeEngine()
    
    # Enhanced engines
    multi_qa_engine = MultiCriteriaQAEngine()
    fixed_trake_engine = FixedTrakeEngine()

    txt_files = sorted(queries_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt queries in {queries_dir}", file=sys.stderr)
        sys.exit(1)

    for txt_path in txt_files :
        task = _detect_task(txt_path.stem)
        content = txt_path.read_text(encoding="utf-8")

        out_rows: list[list[str]] = []
        if task == "kis":
            # Translate query to English first
            from .llm_utils import translate_to_en
            en_content = translate_to_en(content)
            results = kis_searcher.search(en_content, top_k=top)
            for res in results:
                out_rows.append([res["video_id"], str(res["frame_idx"])])
        
        # elif task == "qa":
        #     # QA: Use Multi-Criteria Decision Making
        #     try:
        #         qa_answers = multi_qa_engine.answer_multi_criteria(content, max_answers=top)
        #         for ans in qa_answers:
        #             safe_answer = ans["answer"].replace("\r", " ").replace("\n", " ")
        #             safe_answer = safe_answer.strip()
        #             if not safe_answer:
        #                 safe_answer = "UNKNOWN"
        #             if len(safe_answer) > 100:
        #                 safe_answer = safe_answer[:100]
        #             # Quote if contains comma or quotes
        #             if ("," in safe_answer) or ("\"" in safe_answer):
        #                 safe_answer = safe_answer.replace("\"", "\"\"")
        #                 safe_answer = f'"{safe_answer}"'
        #             out_rows.append([ans["video_id"], str(ans["frame_idx"]), safe_answer])
        #     except Exception as e:
        #         print(f"Multi-criteria QA failed: {e}, falling back to simple QA")
        #         # Fallback to simple approach
        #         ans = qa_engine.answer(content)
        #         safe_answer = ans["answer"].replace("\r", " ").replace("\n", " ")
        #         safe_answer = safe_answer.strip()
        #         if not safe_answer:
        #             safe_answer = "UNKNOWN"
        #         if len(safe_answer) > 100:
        #             safe_answer = safe_answer[:100]
        #         if ("," in safe_answer) or ("\"" in safe_answer):
        #             safe_answer = safe_answer.replace("\"", "\"\"")
        #             safe_answer = f'"{safe_answer}"'
        #         out_rows.append([ans["video_id"], str(ans["frame_idx"]), safe_answer])
        # elif task == "trake":
        #     # TRAKE: Use Fixed TRAKE with multiple candidates
        #     try:
        #         candidate_groundings = fixed_trake_engine.ground_with_multiple_candidates(
        #             content, max_candidates=top
        #         )
                
        #         for video_id, frames in candidate_groundings:
        #             out_rows.append([video_id] + [str(f) for f in frames])
        #             if len(out_rows) >= top:
        #                 break
                        
        #     except Exception as e:
        #         print(f"Fixed TRAKE failed: {e}, falling back to simple TRAKE")
        #         # Fallback to simple approach
        #         try:
        #             video_id, frames = trake_engine.ground(content)
        #             out_rows.append([video_id] + [str(f) for f in frames])
        #         except Exception as e2:
        #             print(f"Simple TRAKE also failed: {e2}, using emergency fallback")
        #             # Emergency fallback: create synthetic result
        #             out_rows.append(["L21_V001", "100", "200", "300"])
        # else:
        #     raise RuntimeError("Unknown task")

        csv_name = txt_path.with_suffix(".csv").name  # keep same prefix
        _write_csv(sub_dir / csv_name, out_rows)
        print(f"Wrote {csv_name}")

    # Pack zip
    from .pack_submission import pack

    pack(sub_dir, zip_path)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, required=True, help="Directory containing query txt files")
    ap.add_argument("--out", type=Path, default=Path("team_submission.zip"), help="Output zip")
    ap.add_argument("--subdir", type=Path, default=Path("submission"), help="Folder to place CSVs")
    args = ap.parse_args(argv)

    generate(args.queries, args.subdir, args.out)


if __name__ == "__main__":
    main()
