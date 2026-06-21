"""
predict_temporal.py
-------------------
Inference with a trained TemporalDeepfakeDetector.

Reads a frames_manifest.json, runs the model over every video,
and writes submission.csv in the Kaggle DFDC format:

  filename,label
  aaaaaa.mp4,0.9312
  bbbbbb.mp4,0.0741
  ...

Also reports log loss / AUC / accuracy on any labeled subset.

Usage:
  python predict_temporal.py \\
      --checkpoint  data/models/temporal_best.pt \\
      --manifest    data/frames/frames_manifest.json \\
      --output      data/submission.csv \\
      --device      cuda
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T

from face_detector import FaceAligner
from temporal_model import TemporalDeepfakeDetector


_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]
_TRANSFORM = T.Compose([T.ToTensor(), T.Normalize(_MEAN, _STD)])


# ── Model loading ──────────────────────────────────────────────────────────────

def load_checkpoint(path: str, device: str) -> tuple[TemporalDeepfakeDetector, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TemporalDeepfakeDetector(
        backbone=cfg["backbone"],
        temporal=cfg["temporal"],
        num_frames=cfg["num_frames"],
        proj_dim=cfg["proj_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=0.0,           # no dropout at inference
        freeze_backbone=False,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)
    print(
        f"Loaded checkpoint from epoch {ckpt['epoch']} "
        f"(val log loss = {ckpt['val_log_loss']:.4f})"
    )
    return model, cfg


# ── Per-video inference ────────────────────────────────────────────────────────

def predict_video(
    frame_paths: list[str],
    model: TemporalDeepfakeDetector,
    aligner: FaceAligner,
    num_frames: int,
    device: str,
) -> float:
    """Return fake probability (0–1) for one video."""
    existing = [p for p in frame_paths if Path(p).exists()]
    if not existing:
        return 0.5  # unknown / no frames

    n = len(existing)
    if n >= num_frames:
        indices = [int(i * n / num_frames) for i in range(num_frames)]
    else:
        indices = [i % n for i in range(num_frames)]
    sampled = [existing[i] for i in indices]

    frames = []
    for path in sampled:
        try:
            img = Image.open(path).convert("RGB")
            face = aligner.align(img)
        except Exception:
            face = Image.new("RGB", (aligner.image_size, aligner.image_size))
        frames.append(_TRANSFORM(face))

    tensor = torch.stack(frames).unsqueeze(0).to(device)   # (1, T, 3, H, W)
    with torch.no_grad():
        logit = model(tensor)
        prob = torch.sigmoid(logit).item()
    return prob


# ── Dataset-level inference ────────────────────────────────────────────────────

def predict_from_manifest(
    manifest_path: str,
    checkpoint_path: str,
    output_path: str,
    device: str,
) -> list[dict]:
    model, cfg = load_checkpoint(checkpoint_path, device)
    num_frames = cfg["num_frames"]
    image_size = cfg.get("image_size", 224)
    aligner = FaceAligner(image_size=image_size, device=device)

    with open(manifest_path) as f:
        manifest = json.load(f)

    results: list[dict] = []
    for video_name, info in tqdm(manifest.items(), desc="Predicting"):
        frame_paths = info.get("frames", [])
        true_label = info.get("label", -1)
        prob = predict_video(frame_paths, model, aligner, num_frames, device)
        results.append({
            "filename": video_name,
            "label": round(prob, 6),               # Kaggle column name
            "prediction": "FAKE" if prob > 0.5 else "REAL",
            "true_label": true_label,
        })

    # ── Write submission.csv ───────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for r in results:
            writer.writerow([r["filename"], r["label"]])
    print(f"\n[OK] Submission saved -> {output_path}  ({len(results)} rows)")

    # ── Evaluation on labeled subset ───────────────────────────────────────────
    from sklearn.metrics import log_loss, roc_auc_score
    labeled = [r for r in results if r["true_label"] != -1]
    if labeled:
        true = np.array([r["true_label"] for r in labeled])
        probs = np.array([r["label"] for r in labeled])
        ll = log_loss(true, probs)
        auc = roc_auc_score(true, probs) if len(np.unique(true)) > 1 else float("nan")
        acc = ((probs > 0.5).astype(int) == true).mean()
        print(f"\nLabeled subset ({len(labeled)} videos):")
        print(f"  Log Loss : {ll:.4f}  <- Kaggle metric")
        print(f"  AUC      : {auc:.4f}")
        print(f"  Accuracy : {acc:.4f}")

    return results


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Predict with temporal deepfake detector")
    parser.add_argument("--checkpoint", required=True, help="Path to temporal_best.pt")
    parser.add_argument("--manifest",   required=True, help="Path to frames_manifest.json")
    parser.add_argument("--output",     default="data/submission.csv")
    parser.add_argument("--device",     default="cuda", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    predict_from_manifest(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        device=args.device,
    )
