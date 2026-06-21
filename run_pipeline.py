"""
run_pipeline.py
---------------
One-command runner for the full deepfake detection pipeline.

Steps:
  1. Extract frames from videos
  2. Embed frames with CLIP + compute zero-shot scores          (always)
  2b. Embed frames with EfficientNet-B0 CNN                    (--use_cnn)
  2c. Analyze frames with Claude vision LLM                    (--use_llm)
  3. Train sklearn classifier on embeddings
  4. Ensemble all available scores and save final predictions

Usage:
  python run_pipeline.py \
      --video_dir   /path/to/dfdc_videos \
      --metadata    /path/to/metadata.json \
      --data_dir    data \
      --n_frames    10 \
      --face_only \
      --classifier  lr \
      --use_cnn \
      --use_llm
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from frame_extractor import process_dataset
from clip_embedder import process_manifest
from classifier import train, predict


def _write_submission_csv(predictions: list[dict], output_path: str) -> None:
    """
    Write Kaggle DFDC submission CSV.
    Format expected by the leaderboard:
        filename,label
        aaaaaa.mp4,0.9234
        bbbbbb.mp4,0.0512
        ...
    'label' is the probability that the video is FAKE (0–1).
    """
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for r in predictions:
            writer.writerow([r["video"], r["fake_probability"]])
    print(f"[OK] Kaggle submission -> {output_path}  ({len(predictions)} rows)")


def _ensemble_scores(
    clip_preds_path: str,
    cnn_preds_path: str | None,
    llm_scores_path: str | None,
    output_path: str,
) -> list[dict]:
    """
    Weighted average of all available scores:
      CLIP classifier  weight 1.0
      CNN  classifier  weight 1.0  (if present)
      LLM  vision      weight 1.5  (if present — stronger semantic signal)
    """
    weights = {"clip": 1.0, "cnn": 1.0, "llm": 1.5}

    with open(clip_preds_path) as f:
        clip_preds = {r["video"]: r for r in json.load(f)}

    cnn_preds: dict = {}
    if cnn_preds_path and os.path.exists(cnn_preds_path):
        with open(cnn_preds_path) as f:
            cnn_preds = {r["video"]: r["fake_probability"] for r in json.load(f)}

    llm_preds: dict = {}
    if llm_scores_path and os.path.exists(llm_scores_path):
        with open(llm_scores_path) as f:
            for k, v in json.load(f).items():
                llm_preds[k] = v["fake_probability"]

    results = []
    for video, clip_r in clip_preds.items():
        clip_score = clip_r["fake_probability"]
        total_w = weights["clip"]
        weighted_sum = clip_score * weights["clip"]

        cnn_score: float | None = None
        if video in cnn_preds:
            cnn_score = cnn_preds[video]
            weighted_sum += cnn_score * weights["cnn"]
            total_w += weights["cnn"]

        llm_score: float | None = None
        if video in llm_preds:
            llm_score = llm_preds[video]
            weighted_sum += llm_score * weights["llm"]
            total_w += weights["llm"]

        ensemble_score = weighted_sum / total_w

        results.append({
            "video": video,
            "fake_probability": round(ensemble_score, 4),
            "prediction": "FAKE" if ensemble_score > 0.5 else "REAL",
            "true_label": clip_r.get("true_label", "unknown"),
            "clip_score": round(clip_score, 4),
            "cnn_score": round(cnn_score, 4) if cnn_score is not None else None,
            "llm_score": round(llm_score, 4) if llm_score is not None else None,
        })

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def run(
    video_dir: str,
    metadata: str | None,
    data_dir: str,
    n_frames: int,
    face_only: bool,
    classifier_name: str,
    device: str,
    skip_extract: bool,
    skip_embed: bool,
    use_cnn: bool,
    use_llm: bool,
    llm_max_frames: int,
    llm_model: str,
):
    data_dir = Path(data_dir)
    frames_dir = data_dir / "frames"
    manifest_path = frames_dir / "frames_manifest.json"

    clip_emb_path = data_dir / "embeddings.npz"
    cnn_emb_path = data_dir / "cnn_embeddings.npz"
    llm_scores_path = data_dir / "llm_scores.json"

    clip_model_path = data_dir / "models" / "clip_classifier.pkl"
    cnn_model_path = data_dir / "models" / "cnn_classifier.pkl"

    clip_preds_path = data_dir / "clip_predictions.json"
    cnn_preds_path = data_dir / "cnn_predictions.json"
    ensemble_preds_path = data_dir / "predictions.json"
    submission_path = data_dir / "submission.csv"

    t0 = time.time()

    # ── Step 1: Extract frames ────────────────────────────────────────────────
    if not skip_extract:
        print("\n" + "=" * 60)
        print("STEP 1 — Frame Extraction")
        print("=" * 60)
        process_dataset(
            video_dir=video_dir,
            output_dir=str(frames_dir),
            metadata_path=metadata,
            n_frames=n_frames,
            face_only=face_only,
        )
    else:
        print(">>  Skipping frame extraction (--skip_extract)")

    # ── Step 2: CLIP embeddings ───────────────────────────────────────────────
    if not skip_embed:
        print("\n" + "=" * 60)
        print("STEP 2 — CLIP Embedding")
        print("=" * 60)
        process_manifest(
            manifest_path=str(manifest_path),
            output_path=str(clip_emb_path),
            device=device,
        )
    else:
        print(">>  Skipping CLIP embedding (--skip_embed)")

    # ── Step 2b: CNN embeddings ───────────────────────────────────────────────
    if use_cnn:
        from cnn_detector import process_manifest as cnn_process_manifest

        print("\n" + "=" * 60)
        print("STEP 2b — CNN Embedding (EfficientNet-B0)")
        print("=" * 60)
        cnn_process_manifest(
            manifest_path=str(manifest_path),
            output_path=str(cnn_emb_path),
            device=device,
        )

    # ── Step 2c: LLM analysis ─────────────────────────────────────────────────
    if use_llm:
        from llm_analyzer import analyze_dataset

        print("\n" + "=" * 60)
        print("STEP 2c — LLM Frame Analysis (Claude Vision)")
        print("=" * 60)
        analyze_dataset(
            manifest_path=str(manifest_path),
            output_path=str(llm_scores_path),
            max_frames=llm_max_frames,
            model=llm_model,
        )

    # ── Step 3: Train classifiers ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3 — Classifier Training")
    print("=" * 60)

    data = np.load(str(clip_emb_path), allow_pickle=True)
    labeled = (data["labels"] != -1).sum()

    if labeled < 2:
        print(f"  Only {labeled} labeled samples. Running zero-shot predictions only.")
        predict(str(clip_emb_path), model_in=None, output_path=str(clip_preds_path))
    else:
        # CLIP classifier
        train(
            embeddings_path=str(clip_emb_path),
            model_out=str(clip_model_path),
            classifier_name=classifier_name,
        )
        predict(
            embeddings_path=str(clip_emb_path),
            model_in=str(clip_model_path),
            output_path=str(clip_preds_path),
        )

        # CNN classifier (if embeddings exist)
        if use_cnn and cnn_emb_path.exists():
            print("\n--- CNN Classifier ---")
            train(
                embeddings_path=str(cnn_emb_path),
                model_out=str(cnn_model_path),
                classifier_name=classifier_name,
            )
            predict(
                embeddings_path=str(cnn_emb_path),
                model_in=str(cnn_model_path),
                output_path=str(cnn_preds_path),
            )

    # ── Step 4: Ensemble ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4 — Ensemble Predictions")
    print("=" * 60)

    ensemble = _ensemble_scores(
        clip_preds_path=str(clip_preds_path),
        cnn_preds_path=str(cnn_preds_path) if use_cnn else None,
        llm_scores_path=str(llm_scores_path) if use_llm else None,
        output_path=str(ensemble_preds_path),
    )

    sources_used = ["CLIP"]
    if use_cnn:
        sources_used.append("CNN")
    if use_llm:
        sources_used.append("LLM")

    print(f"  Ensemble sources : {' + '.join(sources_used)}")
    print(f"  Total videos     : {len(ensemble)}")

    # Accuracy + log loss on labeled subset
    labeled_rows = [r for r in ensemble if r["true_label"] not in ("unknown", -1)]
    if labeled_rows:
        import sklearn.metrics as skm
        true_labels = [
            (1 if r["true_label"] == "FAKE" or r["true_label"] == 1 else 0)
            for r in labeled_rows
        ]
        probs = [r["fake_probability"] for r in labeled_rows]
        preds = [1 if p > 0.5 else 0 for p in probs]
        correct = sum(p == t for p, t in zip(preds, true_labels))
        ll = skm.log_loss(true_labels, probs)
        print(f"  Ensemble log loss: {ll:.4f}  <- Kaggle metric")
        print(f"  Ensemble accuracy: {correct/len(labeled_rows):.3f} ({correct}/{len(labeled_rows)})")

    # ── Generate Kaggle submission.csv ────────────────────────────────────────
    _write_submission_csv(ensemble, str(submission_path))

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"[OK] Pipeline complete in {elapsed / 60:.1f} min")
    print(f"  Frames      : {frames_dir}")
    print(f"  Embeddings  : {clip_emb_path}")
    if use_cnn:
        print(f"  CNN emb     : {cnn_emb_path}")
    if use_llm:
        print(f"  LLM scores  : {llm_scores_path}")
    print(f"  Predictions : {ensemble_preds_path}")
    print(f"  Submission  : {submission_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full deepfake detection pipeline")
    parser.add_argument("--video_dir", required=True, help="Directory with .mp4 video files")
    parser.add_argument("--metadata", default=None, help="DFDC metadata.json with real/fake labels")
    parser.add_argument("--data_dir", default="data", help="Root output directory")
    parser.add_argument("--n_frames", type=int, default=10, help="Frames to extract per video")
    parser.add_argument("--face_only", action="store_true", help="Crop frames to face region")
    parser.add_argument(
        "--classifier",
        default="lr",
        choices=["lr", "svm", "mlp"],
        help="Classifier: lr=Logistic Regression, svm=SVM, mlp=MLP",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--skip_extract", action="store_true", help="Skip frame extraction (reuse existing)")
    parser.add_argument("--skip_embed", action="store_true", help="Skip CLIP embedding (reuse existing)")
    # New flags
    parser.add_argument("--use_cnn", action="store_true", help="Add EfficientNet-B0 CNN embeddings")
    parser.add_argument("--use_llm", action="store_true", help="Add Claude vision LLM analysis")
    parser.add_argument("--llm_max_frames", type=int, default=3, help="Frames per video for LLM (cost control)")
    parser.add_argument(
        "--llm_model",
        default="claude-haiku-4-5-20251001",
        help="Claude model for LLM analysis (haiku=cheapest, sonnet=balanced)",
    )
    args = parser.parse_args()

    run(
        video_dir=args.video_dir,
        metadata=args.metadata,
        data_dir=args.data_dir,
        n_frames=args.n_frames,
        face_only=args.face_only,
        classifier_name=args.classifier,
        device=args.device,
        skip_extract=args.skip_extract,
        skip_embed=args.skip_embed,
        use_cnn=args.use_cnn,
        use_llm=args.use_llm,
        llm_max_frames=args.llm_max_frames,
        llm_model=args.llm_model,
    )
