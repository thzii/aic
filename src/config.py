"""Global configuration for AVSS-LLM demo (offline Codabench submission).
Edit paths if your directory layout differs."""

from pathlib import Path

# Root directory of the project (one level up from this file)
ROOT_DIR = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = ROOT_DIR / "data"
CLIP_FEAT_DIR = DATA_DIR / "clip-features-32-aic25-b1"
MAP_CSV_DIR = DATA_DIR / "map-keyframes-aic25-b1"
KEYFRAME_DIR = DATA_DIR / "download"  # Video files directory

# Index output
INDEX_DIR = ROOT_DIR / "indexes"
INDEX_DIR.mkdir(exist_ok=True)
FAISS_INDEX_FILE = INDEX_DIR / "clip_frame.index"
METADATA_FILE = INDEX_DIR / "clip_frame_meta.parquet"

# CLIP model
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Submission output directory
SUBMISSION_DIR = ROOT_DIR / "submission"
SUBMISSION_DIR.mkdir(exist_ok=True)

