"""Utility functions to compute R-Score for KIS, Q&A, TRAKE.
Ground-truth format expected (CSV):
    video_id,frame_idx[,answer]  # answer only for Q&A
Prediction format identical.
For TRAKE, ground truth has multiple frame columns frame1,frame2,... and epsilon column.
This is a simplified offline evaluator for local testing.
"""
from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import List


def rscore_kis(pred: Path | str, gt: Path | str, epsilon: int = 0):
    """Return R-Score (0 or 1) for KIS task for each sample and their mean."""
    df_pred = pd.read_csv(pred)
    df_gt = pd.read_csv(gt)
    assert len(df_pred) == len(df_gt), "Row mismatch"
    correct = (
        (df_pred["video_id"] == df_gt["video_id"]) &
        (abs(df_pred["frame_idx"] - df_gt["frame_idx"]) <= epsilon)
    )
    return correct.mean(), correct.tolist()


def rscore_qa(pred: Path | str, gt: Path | str, epsilon: int = 0):
    df_pred = pd.read_csv(pred)
    df_gt = pd.read_csv(gt)
    assert len(df_pred) == len(df_gt)
    cond = (
        (df_pred["video_id"] == df_gt["video_id"]) &
        (abs(df_pred["frame_idx"] - df_gt["frame_idx"]) <= epsilon) &
        (df_pred["answer"].str.strip().str.lower() == df_gt["answer"].str.strip().str.lower())
    )
    return cond.mean(), cond.tolist()


def rscore_trake(pred: Path | str, gt: Path | str):
    df_pred = pd.read_csv(pred)
    df_gt = pd.read_csv(gt)
    assert df_pred["video_id"].iloc[0] == df_gt["video_id"].iloc[0], "Video mismatch ⇒ 0 score"
    eps = int(df_gt.get("epsilon", pd.Series([5])).iloc[0])
    frame_cols = [c for c in df_gt.columns if c.startswith("frame")]
    gt_frames = df_gt.loc[0, frame_cols].dropna().astype(int).tolist()
    pred_frames = df_pred.loc[0, frame_cols].dropna().astype(int).tolist()
    matched = 0
    for gf, pf in zip(gt_frames, pred_frames):
        if abs(gf - pf) <= eps:
            matched += 1
    return matched / len(gt_frames) if gt_frames else 0.0


if __name__ == "__main__":
    import argparse, sys
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["kis", "qa", "trake"])
    parser.add_argument("pred")
    parser.add_argument("gt")
    parser.add_argument("--epsilon", type=int, default=0)
    args = parser.parse_args()
    if args.task == "kis":
        score, _ = rscore_kis(args.pred, args.gt, args.epsilon)
    elif args.task == "qa":
        score, _ = rscore_qa(args.pred, args.gt, args.epsilon)
    else:
        score = rscore_trake(args.pred, args.gt)
    print(score)
