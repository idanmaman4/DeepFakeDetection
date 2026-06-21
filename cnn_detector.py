"""
cnn_detector.py
---------------
EfficientNet-B0 based CNN feature extractor for deepfake detection.

Extracts 1280-dim image features per video (mean-pooled across frames)
using a pretrained EfficientNet-B0 backbone. The resulting .npz has the
same structure as CLIP's embeddings.npz so classifier.py can consume it
directly.

Usage:
  python cnn_detector.py \
      --manifest  data/frames/frames_manifest.json \
      --output    data/cnn_embeddings.npz \
      --device    cuda \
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
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


CNN_FEATURE_DIM = 1280  # EfficientNet-B0 avgpool output dim


def build_backbone(device: str = "cpu") -> nn.Module:
    """Load pretrained EfficientNet-B0 and strip the classifier head."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    backbone = models.efficientnet_b0(weights=weights)
    model = nn.Sequential(
        backbone.features,
        backbone.avgpool,
        nn.Flatten(),
    )
    model.eval()
    model.to(device)
    return model


def get_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def embed_frames(
    frame_paths: list[str],
    model: nn.Module,
    transform: transforms.Compose,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Embed a list of frame paths with EfficientNet-B0.
    Returns array of shape (N, 1280).
    """
    all_feats = []

    for i in range(0, len(frame_paths), batch_size):
        batch = frame_paths[i : i + batch_size]
        images = []
        for p in batch:
            try:
                img = Image.open(p).convert("RGB")
                images.append(transform(img))
            except Exception as e:
                print(f"  Warning: could not load {p}: {e}")
                continue

        if not images:
            continue

        tensor = torch.stack(images).to(device)
        with torch.no_grad():
            feats = model(tensor)  # (B, 1280)
        all_feats.append(feats.cpu().numpy())

    if not all_feats:
        return np.zeros((0, CNN_FEATURE_DIM), dtype=np.float32)

    return np.vstack(all_feats).astype(np.float32)


def process_manifest(
    manifest_path: str,
    output_path: str,
    device: str = "cpu",
    batch_size: int = 32,
) -> str:
    """
    Read frames_manifest.json, extract CNN embeddings for each video,
    save to .npz with the same structure as CLIP embeddings.npz:
      - video_names        (N,)
      - embeddings         (N, 1280)
      - zero_shot_scores   (N,)   filled with 0.5 (CNN has no text-based zero-shot)
      - labels             (N,)
    """
    with open(manifest_path) as f:
        manifest = json.load(f)

    print(f"Loading EfficientNet-B0 on {device}...")
    model = build_backbone(device)
    transform = get_transform()

    video_names = []
    all_embeddings = []
    all_labels = []

    for video_name, info in tqdm(manifest.items(), desc="CNN embedding"):
        frame_paths = [p for p in info.get("frames", []) if os.path.exists(p)]
        label = info.get("label", -1)

        if not frame_paths:
            print(f"  Skipping {video_name}: no frames found")
            continue

        frame_embs = embed_frames(frame_paths, model, transform, device, batch_size)

        if len(frame_embs) > 0:
            video_emb = frame_embs.mean(axis=0)
            video_emb = video_emb / (np.linalg.norm(video_emb) + 1e-8)
        else:
            video_emb = np.zeros(CNN_FEATURE_DIM, dtype=np.float32)

        video_names.append(video_name)
        all_embeddings.append(video_emb)
        all_labels.append(label)

    embeddings_arr = np.stack(all_embeddings).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int32)

    os.makedirs(Path(output_path).parent, exist_ok=True)
    np.savez(
        output_path,
        video_names=np.array(video_names),
        embeddings=embeddings_arr,
        zero_shot_scores=np.full(len(video_names), 0.5, dtype=np.float32),
        labels=labels_arr,
    )

    print(f"\n[OK] Saved CNN embeddings -> {output_path}")
    print(f"  Videos embedded : {len(video_names)}")
    labeled = (labels_arr != -1).sum()
    fakes = (labels_arr == 1).sum()
    reals = (labels_arr == 0).sum()
    print(f"  Labeled         : {labeled}  (fake={fakes}, real={reals})")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract CNN embeddings with EfficientNet-B0")
    parser.add_argument("--manifest", required=True, help="Path to frames_manifest.json")
    parser.add_argument("--output", default="data/cnn_embeddings.npz")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    process_manifest(args.manifest, args.output, args.device, args.batch_size)
