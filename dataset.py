"""
dataset.py
----------
PyTorch Dataset for DFDC temporal deepfake detection.

Reads frames_manifest.json (produced by frame_extractor.py), applies
per-frame face alignment via FaceAligner, and returns fixed-length
frame tensors consumable by TemporalDeepfakeDetector.

Label smoothing is applied here so the model outputs calibrated
probabilities rather than over-confident 0/1 predictions — important
for the log-loss Kaggle metric.
"""

import json
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from face_detector import FaceAligner


_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

_TRAIN_TRANSFORM = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
    T.RandomGrayscale(p=0.02),
    T.ToTensor(),
    T.Normalize(_MEAN, _STD),
])

_EVAL_TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(_MEAN, _STD),
])


class DFDCVideoDataset(Dataset):
    """
    Each item returned:
      frames  : (num_frames, 3, image_size, image_size)  float32
      label   : float32 scalar  0.0=real / 1.0=fake (with optional smoothing)

    Unlabeled videos (label == -1) are excluded automatically.

    Args:
        manifest_path:  path to frames_manifest.json
        num_frames:     fixed sequence length T (pads by repeating if video is short)
        image_size:     spatial resolution fed into the backbone
        augment:        enable training-time augmentations
        device:         device for MTCNN face detection ("cpu" or "cuda")
        label_smoothing: smooths hard 0/1 labels to 0.05 / 0.95 — helps
                         with noisy DFDC labels and improves log loss
    """

    def __init__(
        self,
        manifest_path: str,
        num_frames: int = 16,
        image_size: int = 224,
        augment: bool = True,
        device: str = "cpu",
        label_smoothing: float = 0.05,
    ):
        with open(manifest_path) as f:
            manifest = json.load(f)

        self.samples: list[tuple[list[str], int]] = [
            (info["frames"], int(info["label"]))
            for info in manifest.values()
            if info.get("label", -1) != -1 and info.get("frames")
        ]

        self.num_frames = num_frames
        self.label_smoothing = label_smoothing
        self.transform = _TRAIN_TRANSFORM if augment else _EVAL_TRANSFORM
        self.aligner = FaceAligner(image_size=image_size, device=device)

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_paths(self, paths: list[str]) -> list[str]:
        """Evenly sample num_frames paths; repeat from start if video is short."""
        n = len(paths)
        if n >= self.num_frames:
            indices = [int(i * n / self.num_frames) for i in range(self.num_frames)]
        else:
            indices = [i % n for i in range(self.num_frames)]
        return [paths[i] for i in indices]

    def _load_face(self, path: str) -> torch.Tensor:
        """Load one frame, align the face, apply transform → (3, H, W)."""
        try:
            img = Image.open(path).convert("RGB")
            img = self.aligner.align(img)
        except Exception:
            img = Image.new("RGB", (self.aligner.image_size, self.aligner.image_size))
        return self.transform(img)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        paths, raw_label = self.samples[idx]
        sampled = self._sample_paths(paths)

        frames = torch.stack([self._load_face(p) for p in sampled])   # (T, 3, H, W)

        # Label smoothing: real → 0.025 .. fake → 0.975
        label = raw_label * (1.0 - self.label_smoothing) + self.label_smoothing * 0.5
        return frames, torch.tensor(label, dtype=torch.float32)
