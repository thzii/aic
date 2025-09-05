"""Utility to create Codabench submission ZIP.

Improvements:
1. Support arbitrary CSV filenames instead of fixed DEFAULT_FILES.
2. Expect a *submission* directory containing CSV files already named e.g. `query-1-kis.csv`.
3. Zip the *submission* folder itself (required by Codabench guidelines).
Usage:
    python -m src.pack_submission --dir submission --out team_ABC_round1.zip

Expected directory layout before running:
    outputs/
        kis.csv          # video_id,frame_idx
        qa.csv           # video_id,frame_idx,answer
        trake.csv        # video_id,frame1,frame2,...

Usage:
    python -m src.pack_submission --outputs outputs --zip submission/submission.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile



def pack(sub_dir: Path, zip_path: Path):
    if not sub_dir.is_dir():
        raise FileNotFoundError(sub_dir)
    if zip_path.exists():
        zip_path.unlink()
    with ZipFile(zip_path, "w") as zf:
        # Walk through submission dir and add .csv files preserving folder structure
        for csv_path in sub_dir.glob("*.csv"):
            zf.write(csv_path, arcname=f"submission/{csv_path.name}")
    print(f"Created {zip_path} including {len(list(sub_dir.glob('*.csv')))} CSVs")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("submission"), help="Directory containing CSV outputs")
    parser.add_argument("--out", type=Path, default=Path("submission.zip"), help="Output zip path")
    args = parser.parse_args(argv)

    args.dir.mkdir(exist_ok=True, parents=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pack(args.dir, args.out)


if __name__ == "__main__":
    main()
