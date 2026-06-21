"""
clip_embedder.py
----------------
Use OpenAI CLIP (ViT-B/32) to:
  1. Embed each extracted frame as a 512-dim vector
  2. Compute zero-shot real/fake scores via text similarity
  3. Aggregate per-video (mean pooling across frames)
  4. Save embeddings + scores to a .npz file for the classifier

Usage:
  python clip_embedder.py \
      --manifest data/frames/frames_manifest.json \
      --output   data/embeddings.npz \
      --batch_size 32
"""

import argparse
import json
import os
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
import clip  # pip install git+https://github.com/openai/CLIP.git


# ── Text prompts for zero-shot scoring ──────────────────────────────────────
REAL_PROMPTS = [
    "a photo of a real human face",
    "a genuine unaltered face",
    "an authentic person's face",
]

FAKE_PROMPTS = [
    "a deepfake face",
    "a computer-generated fake face",
    "an AI-generated manipulated face",
    "a synthetic deepfake video frame",
]


def load_clip_model(device: str = "cpu"):
    """Load CLIP ViT-B/32 — smallest and fastest, good for CPU."""
    print(f"Loading CLIP ViT-B/32 on {device}...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess


def encode_text_prompts(model, prompts: list[str], device: str) -> torch.Tensor:
    """Encode a list of text prompts -> averaged unit-norm embedding."""
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)  # (N, 512)
        features = features / features.norm(dim=-1, keepdim=True)
        avg = features.mean(dim=0, keepdim=True)
        avg = avg / avg.norm(dim=-1, keepdim=True)
    return avg  # (1, 512)


def embed_frames(
    frame_paths: list[str],
    model,
    preprocess,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Embed a list of frame image paths with CLIP.
    Returns array of shape (N_frames, 512).
    """
    all_embeddings = []

    for i in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[i : i + batch_size]
        images = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                images.append(preprocess(img))
            except Exception as e:
                print(f"  Warning: could not load {p}: {e}")
                continue

        if not images:
            continue

        batch_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch_tensor)  # (B, 512)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embeddings.append(feats.cpu().numpy())

    if not all_embeddings:
        return np.zeros((0, 512), dtype=np.float32)

    return np.vstack(all_embeddings).astype(np.float32)


def zero_shot_score(frame_embeddings: np.ndarray, real_text: np.ndarray, fake_text: np.ndarray) -> float:
    """
    Compute zero-shot deepfake probability for a video.
    Returns float in [0, 1] — higher = more likely fake.
    """
    if len(frame_embeddings) == 0:
        return 0.5  # uncertain

    # Mean-pool frame embeddings
    video_emb = frame_embeddings.mean(axis=0)  # (512,)
    video_emb = video_emb / (np.linalg.norm(video_emb) + 1e-8)

    real_sim = float(np.dot(video_emb, real_text.squeeze()))
    fake_sim = float(np.dot(video_emb, fake_text.squeeze()))

    # Softmax over [real, fake] similarities
    exps = np.exp(np.array([real_sim, fake_sim]) * 100)  # temperature scaling
    prob_fake = exps[1] / exps.sum()
    return float(prob_fake)


def process_manifest(
    manifest_path: str,
    output_path: str,
    batch_size: int = 32,
    device: str = "cpu",
):
    """
    Main processing loop. Reads frames_manifest.json, embeds all videos,
    saves embeddings.npz with keys:
      - video_names:   (N,)        string array of video filenames
      - embeddings:    (N, 512)    CLIP video-level embeddings
      - zero_shot_scores: (N,)     float fake probability from text similarity
      - labels:        (N,)        int array (0=real, 1=fake, -1=unknown)
    """
    with open(manifest_path) as f:
        manifest = json.load(f)

    model, preprocess = load_clip_model(device)

    # Pre-encode text anchors
    real_text = encode_text_prompts(model, REAL_PROMPTS, device).numpy()
    fake_text = encode_text_prompts(model, FAKE_PROMPTS, device).numpy()

    video_names = []
    all_embeddings = []
    all_scores = []
    all_labels = []

    for video_name, info in tqdm(manifest.items(), desc="Embedding videos"):
        frame_paths = info.get("frames", [])
        label = info.get("label", -1)

        # Filter to existing frames
        frame_paths = [p for p in frame_paths if os.path.exists(p)]

        if not frame_paths:
            print(f"  Skipping {video_name}: no frames found")
            continue

        # Embed frames
        frame_embeddings = embed_frames(frame_paths, model, preprocess, device, batch_size)

        # Mean-pool to video-level embedding
        if len(frame_embeddings) > 0:
            video_emb = frame_embeddings.mean(axis=0)
            video_emb = video_emb / (np.linalg.norm(video_emb) + 1e-8)
        else:
            video_emb = np.zeros(512, dtype=np.float32)

        # Zero-shot score
        score = zero_shot_score(frame_embeddings, real_text, fake_text)

        video_names.append(video_name)
        all_embeddings.append(video_emb)
        all_scores.append(score)
        all_labels.append(label)

    # Stack and save
    embeddings_arr = np.stack(all_embeddings).astype(np.float32)  # (N, 512)
    scores_arr = np.array(all_scores, dtype=np.float32)
    labels_arr = np.array(all_labels, dtype=np.int32)

    os.makedirs(Path(output_path).parent, exist_ok=True)
    np.savez(
        output_path,
        video_names=np.array(video_names),
        embeddings=embeddings_arr,
        zero_shot_scores=scores_arr,
        labels=labels_arr,
    )

    print(f"\n[OK] Saved embeddings -> {output_path}")
    print(f"  Videos embedded : {len(video_names)}")
    labeled = (labels_arr != -1).sum()
    fakes = (labels_arr == 1).sum()
    reals = (labels_arr == 0).sum()
    print(f"  Labeled          : {labeled}  (fake={fakes}, real={reals})")

    # Quick zero-shot accuracy (if labels available)
    if labeled > 0:
        mask = labels_arr != -1
        preds = (scores_arr[mask] > 0.5).astype(int)
        acc = (preds == labels_arr[mask]).mean()
        print(f"  Zero-shot accuracy (threshold=0.5): {acc:.3f}")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed video frames with CLIP")
    parser.add_argument("--manifest", required=True, help="Path to frames_manifest.json")
    parser.add_argument("--output", default="data/embeddings.npz", help="Output .npz path")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    process_manifest(
        manifest_path=args.manifest,
        output_path=args.output,
        batch_size=args.batch_size,
        device=args.device,
    )
