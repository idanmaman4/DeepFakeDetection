"""
frame_extractor.py
------------------
Extract N evenly-spaced frames from each video in the DFDC dataset.
Saves frames as JPEGs under:
  output_dir/
    <video_stem>/
      frame_0000.jpg
      frame_0001.jpg
      ...

Usage:
  python frame_extractor.py \
      --video_dir data/videos \
      --output_dir data/frames \
      --n_frames 10 \
      --face_only        # optional: crop to face region
"""

import argparse
import os
import cv2
import json
from pathlib import Path
from tqdm import tqdm


def extract_frames(video_path: str, output_dir: str, n_frames: int = 10) -> list[str]:
    """
    Extract n_frames evenly-spaced frames from a video.
    Returns list of saved frame paths.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return []

    indices = [int(i * total / n_frames) for i in range(n_frames)]
    saved = []

    os.makedirs(output_dir, exist_ok=True)

    for idx, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        out_path = os.path.join(output_dir, f"frame_{idx:04d}.jpg")
        cv2.imwrite(out_path, frame)
        saved.append(out_path)

    cap.release()
    return saved


def extract_faces(video_path: str, output_dir: str, n_frames: int = 10) -> list[str]:
    """
    Extract frames and crop to the largest detected face.
    Falls back to full frame if no face found.
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return []

    indices = [int(i * total / n_frames) for i in range(n_frames)]
    saved = []

    os.makedirs(output_dir, exist_ok=True)

    for idx, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        if len(faces) > 0:
            # pick largest face
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            # add padding
            pad = int(0.2 * max(w, h))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            crop = frame[y1:y2, x1:x2]
        else:
            crop = frame  # fallback: full frame

        out_path = os.path.join(output_dir, f"frame_{idx:04d}.jpg")
        cv2.imwrite(out_path, crop)
        saved.append(out_path)

    cap.release()
    return saved


def _load_dfdc_labels(metadata_path: str) -> dict[str, int]:
    """Parse a DFDC metadata.json -> {filename: 0/1}."""
    with open(metadata_path) as f:
        meta = json.load(f)
    return {
        fname: (1 if info.get("label", "").upper() == "FAKE" else 0)
        for fname, info in meta.items()
    }


def _is_dfdc_multipart(video_dir: Path) -> bool:
    """Return True if video_dir contains dfdc_train_part_XX sub-directories."""
    return any(
        d.is_dir() and (d / "metadata.json").exists()
        for d in video_dir.iterdir()
    )


def process_dataset(
    video_dir: str,
    output_dir: str,
    metadata_path: str | None,
    n_frames: int = 10,
    face_only: bool = False,
    extensions: tuple = (".mp4", ".avi", ".mov"),
):
    """
    Process all videos in video_dir.

    Auto-detects the DFDC multi-part layout (each sub-directory has its own
    metadata.json). Falls back to single-directory mode with an optional
    top-level metadata_path.
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    extractor = extract_faces if face_only else extract_frames

    # ── Collect (video_path, label) pairs ─────────────────────────────────────
    video_entries: list[tuple[Path, int]] = []

    if _is_dfdc_multipart(video_dir):
        # DFDC structure: multiple part dirs, each with their own metadata.json
        parts = sorted(d for d in video_dir.iterdir() if d.is_dir())
        print(f"Detected DFDC multi-part layout — {len(parts)} part directories")
        for part_dir in parts:
            part_meta_path = part_dir / "metadata.json"
            part_labels = _load_dfdc_labels(str(part_meta_path)) if part_meta_path.exists() else {}
            for p in part_dir.iterdir():
                if p.suffix.lower() in extensions:
                    label = part_labels.get(p.name, -1)
                    video_entries.append((p, label))
    else:
        # Single directory — load optional top-level metadata
        labels: dict[str, int] = {}
        if metadata_path and os.path.exists(metadata_path):
            labels = _load_dfdc_labels(metadata_path)
            print(f"Loaded labels for {len(labels)} videos")
        for p in video_dir.rglob("*"):
            if p.suffix.lower() in extensions:
                video_entries.append((p, labels.get(p.name, -1)))

    print(f"Found {len(video_entries)} videos in {video_dir}")

    # ── Extract frames ─────────────────────────────────────────────────────────
    results: dict[str, dict] = {}
    for video_path, label in tqdm(video_entries, desc="Extracting frames"):
        out_subdir = output_dir / video_path.stem
        frames = extractor(str(video_path), str(out_subdir), n_frames=n_frames)
        results[video_path.name] = {
            "frames": frames,
            "label": label,
            "n_extracted": len(frames),
        }

    # ── Save manifest ──────────────────────────────────────────────────────────
    manifest_path = output_dir / "frames_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved manifest -> {manifest_path}")
    print(f"Total videos processed: {len(results)}")
    labeled = sum(1 for v in results.values() if v["label"] != -1)
    fakes = sum(1 for v in results.values() if v["label"] == 1)
    reals = sum(1 for v in results.values() if v["label"] == 0)
    print(f"  Labeled: {labeled}  |  Fake: {fakes}  |  Real: {reals}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from DFDC videos")
    parser.add_argument("--video_dir", required=True, help="Directory containing .mp4 files")
    parser.add_argument("--output_dir", default="data/frames", help="Where to save frames")
    parser.add_argument("--metadata", default=None, help="Path to DFDC metadata.json")
    parser.add_argument("--n_frames", type=int, default=10, help="Frames per video")
    parser.add_argument("--face_only", action="store_true", help="Crop to face region")
    args = parser.parse_args()

    process_dataset(
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        metadata_path=args.metadata,
        n_frames=args.n_frames,
        face_only=args.face_only,
    )
