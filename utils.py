"""
DeepFake Detection — Video & Face Utilities

Functions for frame extraction and RetinaFace-based face detection/cropping.
Requires: opencv-python, numpy, retina-face, tf-keras
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from retinaface import RetinaFace


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FaceLandmarks:
    """5-point facial landmarks from RetinaFace."""
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    mouth_right: tuple[float, float]
    mouth_left: tuple[float, float]


@dataclass
class FaceDetection:
    """Single detected face with bounding box, score, and landmarks."""
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    score: float
    landmarks: FaceLandmarks
    crop: np.ndarray | None = field(default=None, repr=False)


@dataclass
class VideoInfo:
    """Metadata for a video file."""
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


# ---------------------------------------------------------------------------
# 1. Frame extraction
# ---------------------------------------------------------------------------

def get_video_info(video_path: str | Path) -> VideoInfo:
    """Extract metadata from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()

    return VideoInfo(
        path=Path(video_path),
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_sec=duration,
    )


def extract_frames(
    video_path: str | Path,
    num_frames: int = 16,
    transform=None,
) -> np.ndarray:
    """Extract evenly-spaced frames from a video.

    Args:
        video_path: Path to .mp4 file.
        num_frames: How many frames to sample.
        transform: Optional callable applied per frame (expects numpy HWC uint8).

    Returns:
        numpy array of shape (N, H, W, 3), float32 in [0, 1] (or whatever transform produces).
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise ValueError(f"Cannot read video (0 frames): {video_path}")

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames: list[np.ndarray] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if transform:
            frames.append(transform(frame))
        else:
            frames.append(frame.astype(np.float32) / 255.0)

    cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from: {video_path}")

    return np.stack(frames)  # (N, H, W, 3)


def extract_all_frames(video_path: str | Path) -> list[np.ndarray]:
    """Extract every frame as a list of RGB numpy arrays (H, W, 3) uint8."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# 2. RetinaFace — detect, crop, landmarks
# ---------------------------------------------------------------------------

def detect_faces(
    frame: np.ndarray,
    min_score: float = 0.9,
) -> list[FaceDetection]:
    """Detect faces in a single frame using RetinaFace.

    Args:
        frame: RGB numpy array (H, W, 3) uint8.
        min_score: Minimum confidence threshold.

    Returns:
        List of FaceDetection sorted by score descending.
    """
    # RetinaFace expects BGR
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    raw = RetinaFace.detect_faces(bgr)

    if not isinstance(raw, dict):
        return []

    detections = []
    for _key, face in raw.items():
        score = float(face["score"])
        if score < min_score:
            continue

        x1, y1, x2, y2 = [int(v) for v in face["facial_area"]]
        lm = face["landmarks"]
        landmarks = FaceLandmarks(
            right_eye=(float(lm["right_eye"][0]), float(lm["right_eye"][1])),
            left_eye=(float(lm["left_eye"][0]), float(lm["left_eye"][1])),
            nose=(float(lm["nose"][0]), float(lm["nose"][1])),
            mouth_right=(float(lm["mouth_right"][0]), float(lm["mouth_right"][1])),
            mouth_left=(float(lm["mouth_left"][0]), float(lm["mouth_left"][1])),
        )
        detections.append(FaceDetection(
            bbox=(x1, y1, x2, y2),
            score=score,
            landmarks=landmarks,
        ))

    detections.sort(key=lambda d: d.score, reverse=True)
    return detections


def crop_face(
    frame: np.ndarray,
    detection: FaceDetection,
    margin: float = 0.3,
    output_size: tuple[int, int] | None = (224, 224),
) -> np.ndarray:
    """Crop a detected face from frame with margin.

    Args:
        frame: RGB numpy array (H, W, 3).
        detection: FaceDetection with bbox.
        margin: Fractional padding around bbox (0.3 = 30% extra on each side).
        output_size: Resize crop to (W, H). None keeps original size.

    Returns:
        Cropped RGB numpy array.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = detection.bbox
    bw, bh = x2 - x1, y2 - y1

    # Add margin
    x1 = max(0, int(x1 - bw * margin))
    y1 = max(0, int(y1 - bh * margin))
    x2 = min(w, int(x2 + bw * margin))
    y2 = min(h, int(y2 + bh * margin))

    crop = frame[y1:y2, x1:x2]

    if output_size is not None:
        crop = cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)

    return crop


def detect_and_crop_face(
    frame: np.ndarray,
    margin: float = 0.3,
    output_size: tuple[int, int] | None = (224, 224),
    min_score: float = 0.9,
) -> FaceDetection | None:
    """Detect the main (highest-score) face and crop it.

    Returns FaceDetection with .crop populated, or None if no face found.
    """
    detections = detect_faces(frame, min_score=min_score)
    if not detections:
        return None

    best = detections[0]
    best.crop = crop_face(frame, best, margin=margin, output_size=output_size)
    return best


def extract_face_crops(
    video_path: str | Path,
    num_frames: int = 16,
    margin: float = 0.3,
    output_size: tuple[int, int] = (224, 224),
    min_score: float = 0.9,
) -> list[FaceDetection]:
    """Extract faces from evenly-spaced video frames.

    Returns list of FaceDetection (one per frame where a face was found),
    each with .crop populated.
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise ValueError(f"Cannot read video: {video_path}")

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    results: list[FaceDetection] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        det = detect_and_crop_face(
            frame_rgb,
            margin=margin,
            output_size=output_size,
            min_score=min_score,
        )
        if det is not None:
            results.append(det)

    cap.release()
    return results


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def draw_face_detections(
    frame: np.ndarray,
    detections: list[FaceDetection],
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes and landmarks on frame (returns copy)."""
    img = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        # Bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), line_thickness)
        # Score
        cv2.putText(
            img, f"{det.score:.2f}", (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        # Landmarks
        lm = det.landmarks
        for point in [lm.right_eye, lm.left_eye, lm.nose, lm.mouth_right, lm.mouth_left]:
            cv2.circle(img, (int(point[0]), int(point[1])), 3, (255, 0, 0), -1)

    return img


# ---------------------------------------------------------------------------
# 3. Face alignment & region annotation
# ---------------------------------------------------------------------------

def align_face(
    frame: np.ndarray,
    detection: FaceDetection,
    output_size: tuple[int, int] = (256, 256),
    margin: float = 0.4,
) -> np.ndarray:
    """Align face using eye positions — rotates so eyes are horizontal, then crops.

    Args:
        frame: RGB numpy array (H, W, 3).
        detection: FaceDetection with landmarks.
        output_size: (W, H) of output aligned face.
        margin: Extra padding around the face region.

    Returns:
        Aligned face as RGB numpy array.
    """
    lm = detection.landmarks
    left_eye = np.array(lm.left_eye)
    right_eye = np.array(lm.right_eye)

    # Angle between eyes
    dx = left_eye[0] - right_eye[0]
    dy = left_eye[1] - right_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    # Eye center as rotation pivot
    eye_center = ((left_eye + right_eye) / 2).astype(int)

    # Rotation matrix
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D(tuple(eye_center.astype(float)), angle, scale=1.0)
    rotated = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_CUBIC)

    # Transform all landmarks to rotated space
    def _rotate_point(pt: tuple[float, float]) -> np.ndarray:
        p = np.array([pt[0], pt[1], 1.0])
        return (M @ p).astype(float)

    r_left_eye = _rotate_point(lm.left_eye)
    r_right_eye = _rotate_point(lm.right_eye)
    r_nose = _rotate_point(lm.nose)
    r_mouth_l = _rotate_point(lm.mouth_left)
    r_mouth_r = _rotate_point(lm.mouth_right)

    # Compute crop box from rotated landmarks
    all_pts = np.array([r_left_eye, r_right_eye, r_nose, r_mouth_l, r_mouth_r])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)

    bw = max_x - min_x
    bh = max_y - min_y
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2

    # Square crop with margin
    side = max(bw, bh) * (1 + margin * 2)
    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(w, int(cx + side / 2))
    y2 = min(h, int(cy + side / 2))

    aligned = rotated[y1:y2, x1:x2]
    if aligned.size == 0:
        # Fallback: use original crop
        bx1, by1, bx2, by2 = detection.bbox
        aligned = frame[by1:by2, bx1:bx2]

    aligned = cv2.resize(aligned, output_size, interpolation=cv2.INTER_AREA)
    return aligned


@dataclass
class FaceRegion:
    """A labeled rectangular region on a face."""
    name: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: tuple[int, int, int]       # RGB color


def estimate_face_regions(
    detection: FaceDetection,
    frame_shape: tuple[int, int],
) -> list[FaceRegion]:
    """Estimate facial regions (eyes, nose, mouth, forehead, jaw) from 5-point landmarks.

    Uses landmark geometry to approximate region bounding boxes.

    Args:
        detection: FaceDetection with landmarks.
        frame_shape: (H, W) of the frame.

    Returns:
        List of FaceRegion with name, bbox, and color.
    """
    lm = detection.landmarks
    h, w = frame_shape[:2]

    re = np.array(lm.right_eye)
    le = np.array(lm.left_eye)
    nose = np.array(lm.nose)
    mr = np.array(lm.mouth_right)
    ml = np.array(lm.mouth_left)

    # Inter-eye distance drives all region sizes
    eye_dist = np.linalg.norm(le - re)
    eye_w = eye_dist * 0.45  # half-width of each eye box
    eye_h = eye_dist * 0.25  # half-height of each eye box

    def _clamp(x1, y1, x2, y2):
        return (
            max(0, int(x1)), max(0, int(y1)),
            min(w, int(x2)), min(h, int(y2)),
        )

    regions = []

    # Right eye region
    regions.append(FaceRegion(
        name="Right Eye",
        bbox=_clamp(re[0] - eye_w, re[1] - eye_h, re[0] + eye_w, re[1] + eye_h),
        color=(0, 200, 255),  # cyan
    ))

    # Left eye region
    regions.append(FaceRegion(
        name="Left Eye",
        bbox=_clamp(le[0] - eye_w, le[1] - eye_h, le[0] + eye_w, le[1] + eye_h),
        color=(0, 200, 255),  # cyan
    ))

    # Nose region — from between eyes down to nose tip + below
    nose_top_y = (re[1] + le[1]) / 2
    nose_w = eye_dist * 0.35
    nose_bottom = nose[1] + eye_dist * 0.2
    regions.append(FaceRegion(
        name="Nose",
        bbox=_clamp(nose[0] - nose_w, nose_top_y, nose[0] + nose_w, nose_bottom),
        color=(0, 255, 100),  # green
    ))

    # Mouth region
    mouth_cx = (mr[0] + ml[0]) / 2
    mouth_cy = (mr[1] + ml[1]) / 2
    mouth_w = np.linalg.norm(ml - mr) * 0.65
    mouth_h = eye_dist * 0.3
    regions.append(FaceRegion(
        name="Mouth",
        bbox=_clamp(mouth_cx - mouth_w, mouth_cy - mouth_h,
                    mouth_cx + mouth_w, mouth_cy + mouth_h),
        color=(255, 100, 100),  # red
    ))

    # Forehead region — above eyes
    eye_center_y = (re[1] + le[1]) / 2
    forehead_top = eye_center_y - eye_dist * 0.8
    forehead_bottom = eye_center_y - eye_dist * 0.15
    forehead_cx = (re[0] + le[0]) / 2
    forehead_hw = eye_dist * 0.65
    regions.append(FaceRegion(
        name="Forehead",
        bbox=_clamp(forehead_cx - forehead_hw, forehead_top,
                    forehead_cx + forehead_hw, forehead_bottom),
        color=(255, 200, 0),  # yellow
    ))

    # Jaw / chin region — below mouth
    jaw_cx = mouth_cx
    jaw_top = mouth_cy + mouth_h
    jaw_bottom = mouth_cy + eye_dist * 0.6
    jaw_hw = eye_dist * 0.55
    regions.append(FaceRegion(
        name="Jaw/Chin",
        bbox=_clamp(jaw_cx - jaw_hw, jaw_top, jaw_cx + jaw_hw, jaw_bottom),
        color=(200, 100, 255),  # purple
    ))

    # Full head bbox — enlarged from detection bbox
    x1, y1, x2, y2 = detection.bbox
    bw, bh = x2 - x1, y2 - y1
    head_margin = 0.15
    regions.append(FaceRegion(
        name="Head",
        bbox=_clamp(x1 - bw * head_margin, y1 - bh * head_margin * 1.5,
                    x2 + bw * head_margin, y2 + bh * head_margin),
        color=(255, 255, 255),  # white
    ))

    return regions


def draw_face_regions(
    frame: np.ndarray,
    detection: FaceDetection,
    line_thickness: int = 2,
    font_scale: float = 0.5,
    show_landmarks: bool = True,
) -> np.ndarray:
    """Draw labeled region boxes for all recognized facial areas.

    Annotates: Head, Forehead, Right Eye, Left Eye, Nose, Mouth, Jaw/Chin.
    Also draws 5-point landmarks if show_landmarks=True.

    Args:
        frame: RGB numpy array (H, W, 3).
        detection: FaceDetection with landmarks.
        line_thickness: Border thickness.
        font_scale: Label text size.
        show_landmarks: Draw landmark dots.

    Returns:
        Annotated RGB numpy array (copy).
    """
    img = frame.copy()
    regions = estimate_face_regions(detection, frame.shape)

    for region in regions:
        x1, y1, x2, y2 = region.bbox
        color = region.color

        # Draw rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)

        # Label background
        label = region.name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y = max(y1 - 4, th + 4)
        cv2.rectangle(img, (x1, label_y - th - 4), (x1 + tw + 6, label_y + 2), color, -1)
        cv2.putText(
            img, label, (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA,
        )

    if show_landmarks:
        lm = detection.landmarks
        landmark_names = {
            "RE": lm.right_eye, "LE": lm.left_eye,
            "N": lm.nose, "MR": lm.mouth_right, "ML": lm.mouth_left,
        }
        for name, pt in landmark_names.items():
            cx, cy = int(pt[0]), int(pt[1])
            cv2.circle(img, (cx, cy), 4, (255, 0, 0), -1)
            cv2.putText(
                img, name, (cx + 5, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1, cv2.LINE_AA,
            )

    return img


def align_and_annotate_face(
    frame: np.ndarray,
    min_score: float = 0.9,
    align_size: tuple[int, int] = (512, 512),
    margin: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, FaceDetection | None]:
    """Full pipeline: detect → align → annotate regions.

    Returns:
        (annotated_original, aligned_annotated, detection)
        Returns (original, original, None) if no face found.
    """
    detections = detect_faces(frame, min_score=min_score)
    if not detections:
        return frame, frame, None

    det = detections[0]

    # Annotate original frame with regions
    annotated_orig = draw_face_regions(frame, det)

    # Align face
    aligned = align_face(frame, det, output_size=align_size, margin=margin)

    # Re-detect on aligned face to get new landmarks for annotation
    aligned_dets = detect_faces(aligned, min_score=0.5)
    if aligned_dets:
        annotated_aligned = draw_face_regions(aligned, aligned_dets[0])
    else:
        annotated_aligned = aligned

    return annotated_orig, annotated_aligned, det


# ---------------------------------------------------------------------------
# Region names accepted by blackout / occlusion utils
# ---------------------------------------------------------------------------
REGION_NAMES = (
    "right_eye", "left_eye", "eyes",       # "eyes" = both
    "nose", "mouth", "forehead", "jaw",
    "head",
)


def _resolve_region_names(
    regions: list[FaceRegion],
    names: str | Sequence[str],
) -> list[FaceRegion]:
    """Map user-friendly names to FaceRegion objects.

    Accepts single string or list.  Shortcuts:
        "eyes" → Right Eye + Left Eye
        "jaw"  → Jaw/Chin
    """
    if isinstance(names, str):
        names = [names]

    _alias = {
        "right_eye": ["Right Eye"],
        "left_eye":  ["Left Eye"],
        "eyes":      ["Right Eye", "Left Eye"],
        "nose":      ["Nose"],
        "mouth":     ["Mouth"],
        "forehead":  ["Forehead"],
        "jaw":       ["Jaw/Chin"],
        "head":      ["Head"],
    }

    target_names: set[str] = set()
    for n in names:
        key = n.lower().strip()
        if key in _alias:
            target_names.update(_alias[key])
        else:
            # Try direct match against region.name
            target_names.add(n)

    return [r for r in regions if r.name in target_names]


def blackout_regions(
    frame: np.ndarray,
    detection: FaceDetection,
    region_names: str | Sequence[str],
    fill_color: tuple[int, int, int] = (0, 0, 0),
    feather: int = 0,
) -> np.ndarray:
    """Black out (or fill) specific facial regions.

    Args:
        frame: RGB numpy array (H, W, 3).
        detection: FaceDetection with landmarks.
        region_names: Which regions to occlude. One or more of:
            "right_eye", "left_eye", "eyes", "nose", "mouth",
            "forehead", "jaw", "head".
        fill_color: Color to fill with (default black).
        feather: Gaussian blur radius for soft edges. 0 = hard edge.

    Returns:
        Frame copy with specified regions filled.
    """
    img = frame.copy()
    regions = estimate_face_regions(detection, frame.shape)
    targets = _resolve_region_names(regions, region_names)

    if feather > 0:
        # Soft-edge: build mask, blur it, blend
        mask = np.zeros(frame.shape[:2], dtype=np.float32)
        for r in targets:
            x1, y1, x2, y2 = r.bbox
            mask[y1:y2, x1:x2] = 1.0
        ksize = feather * 2 + 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
        mask_3ch = mask[:, :, np.newaxis]
        fill = np.full_like(frame, fill_color, dtype=np.uint8)
        img = (frame * (1 - mask_3ch) + fill * mask_3ch).astype(np.uint8)
    else:
        for r in targets:
            x1, y1, x2, y2 = r.bbox
            img[y1:y2, x1:x2] = fill_color

    return img


def blackout_all_except(
    frame: np.ndarray,
    detection: FaceDetection,
    keep_regions: str | Sequence[str],
    fill_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Black out everything EXCEPT the specified regions.

    Useful for isolating just the eyes or just the mouth for analysis.

    Args:
        frame: RGB numpy array (H, W, 3).
        detection: FaceDetection with landmarks.
        keep_regions: Region names to keep visible.
        fill_color: Fill color for blacked-out area.

    Returns:
        Frame copy with only specified regions visible.
    """
    regions = estimate_face_regions(detection, frame.shape)
    keep = _resolve_region_names(regions, keep_regions)

    img = np.full_like(frame, fill_color, dtype=np.uint8)
    for r in keep:
        x1, y1, x2, y2 = r.bbox
        img[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

    return img


def blackout_face_regions_grid(
    frame: np.ndarray,
    detection: FaceDetection,
    fill_color: tuple[int, int, int] = (0, 0, 0),
    feather: int = 0,
) -> dict[str, np.ndarray]:
    """Generate a dict of frames, each with one region blacked out.

    Returns:
        Dict mapping region name → frame with that region occluded.
    """
    single_names = ["right_eye", "left_eye", "nose", "mouth", "forehead", "jaw"]
    results = {}
    for name in single_names:
        results[name] = blackout_regions(
            frame, detection, name,
            fill_color=fill_color, feather=feather,
        )
    # Also add "eyes" (both)
    results["eyes"] = blackout_regions(
        frame, detection, "eyes",
        fill_color=fill_color, feather=feather,
    )
    return results
