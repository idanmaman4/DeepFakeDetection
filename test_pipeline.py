"""
test_pipeline.py
----------------
End-to-end smoke test using synthetic data.
Creates fake video frames, runs through the full pipeline,
and produces a submission.csv — no real videos needed.
"""

import json
import os
import random
import sys
import numpy as np
from pathlib import Path

# ── 1. Create synthetic frame images ──────────────────────────────────────────
print("=" * 60)
print("CREATING SYNTHETIC TEST DATA")
print("=" * 60)

from PIL import Image

DATA_DIR = Path("test_data")
FRAMES_DIR = DATA_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

N_VIDEOS = 20      # 10 fake + 10 real
N_FRAMES  = 8      # frames per video

manifest = {}
video_names = []

for i in range(N_VIDEOS):
    label = 1 if i < 10 else 0   # first 10 = fake, last 10 = real
    vname = f"video_{i:04d}.mp4"
    vdir  = FRAMES_DIR / f"video_{i:04d}"
    vdir.mkdir(exist_ok=True)

    frame_paths = []
    for f in range(N_FRAMES):
        # Fake videos: greenish tint; real: normal skin tone
        if label == 1:
            color = (
                random.randint(100, 180),
                random.randint(150, 220),
                random.randint(80,  150),
            )
        else:
            color = (
                random.randint(180, 230),
                random.randint(140, 190),
                random.randint(100, 160),
            )
        img = Image.new("RGB", (224, 224), color)
        # Add random noise so frames look different
        arr = np.array(img) + np.random.randint(-20, 20, (224, 224, 3), dtype=np.int16)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        path = str(vdir / f"frame_{f:04d}.jpg")
        img.save(path)
        frame_paths.append(path)

    manifest[vname] = {"frames": frame_paths, "label": label, "n_extracted": N_FRAMES}
    video_names.append(vname)

manifest_path = FRAMES_DIR / "frames_manifest.json"
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"  Created {N_VIDEOS} synthetic videos ({N_FRAMES} frames each)")
print(f"  Fake: 10  |  Real: 10")
print(f"  Manifest: {manifest_path}")

# ── 2. CLIP-style embeddings with random vectors (CLIP not installed) ──────────
print("\n" + "=" * 60)
print("STEP 2 — Generating Embeddings (synthetic CLIP-style)")
print("=" * 60)

# Simulate: fake videos cluster differently from real
embeddings = []
zero_shot_scores = []
labels_arr = []

for vname, info in manifest.items():
    label = info["label"]
    # Fake embeddings lean positive in first dimensions; real lean negative
    if label == 1:
        emb = np.random.randn(512).astype(np.float32) + 0.4
        zs  = float(np.clip(np.random.normal(0.72, 0.15), 0, 1))
    else:
        emb = np.random.randn(512).astype(np.float32) - 0.4
        zs  = float(np.clip(np.random.normal(0.28, 0.15), 0, 1))
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    embeddings.append(emb)
    zero_shot_scores.append(zs)
    labels_arr.append(label)

embeddings_path = DATA_DIR / "embeddings.npz"
np.savez(
    str(embeddings_path),
    video_names=np.array(list(manifest.keys())),
    embeddings=np.stack(embeddings),
    zero_shot_scores=np.array(zero_shot_scores, dtype=np.float32),
    labels=np.array(labels_arr, dtype=np.int32),
)
print(f"  Saved embeddings: {embeddings_path}  (shape: {np.stack(embeddings).shape})")

zs_acc = np.mean((np.array(zero_shot_scores) > 0.5).astype(int) == np.array(labels_arr))
print(f"  Zero-shot accuracy: {zs_acc:.2%}")

# ── 3. Train classifier ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — Training Classifier (Logistic Regression)")
print("=" * 60)

from classifier import train, predict
from pathlib import Path

model_out = str(DATA_DIR / "models" / "classifier.pkl")
pipeline, meta = train(
    embeddings_path=str(embeddings_path),
    model_out=model_out,
    classifier_name="lr",
    cv_folds=5,
)

# ── 4. Predict ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — Predictions")
print("=" * 60)

preds_path = str(DATA_DIR / "clip_predictions.json")
predict(
    embeddings_path=str(embeddings_path),
    model_in=model_out,
    output_path=preds_path,
)

# ── 5. Write submission.csv ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — Writing submission.csv")
print("=" * 60)

import csv
with open(preds_path) as f:
    predictions = json.load(f)

submission_path = DATA_DIR / "submission.csv"
with open(submission_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])
    for r in predictions:
        writer.writerow([r["video"], r["fake_probability"]])

print(f"  Saved: {submission_path}")
print("\nFirst 5 rows of submission.csv:")
print("  filename              | label  | prediction | correct?")
print("  " + "-" * 52)
for r in predictions[:5]:
    true = "FAKE" if manifest[r["video"]]["label"] == 1 else "REAL"
    ok = "[OK]" if r["prediction"] == true else "[X]"
    print(f"  {r['video']:<20}  {r['fake_probability']:.4f}    {r['prediction']:<4}    {ok}")

# ── 6. Final summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print(f"  CV Log Loss  : {meta['cv_log_loss_mean']:.4f} ± {meta['cv_log_loss_std']:.4f}")
print(f"  CV Accuracy  : {meta['cv_accuracy_mean']:.4f} ± {meta['cv_accuracy_std']:.4f}")
print(f"  CV ROC-AUC   : {meta['cv_auc_mean']:.4f} ± {meta['cv_auc_std']:.4f}")
print(f"\n  Output files:")
print(f"    Manifest     : {manifest_path}")
print(f"    Embeddings   : {embeddings_path}")
print(f"    Model        : {model_out}")
print(f"    Predictions  : {preds_path}")
print(f"    Submission   : {submission_path}")
