"""
llm_analyzer.py
---------------
Use Claude's vision API to analyze video frames for deepfake indicators.

Sends a sample of frames from each video to Claude and asks it to score
how likely the face is to be AI-generated or digitally manipulated.
Outputs a JSON file with per-video fake probabilities that run_pipeline.py
uses in the final ensemble.

Requires: ANTHROPIC_API_KEY environment variable.

Usage:
  python llm_analyzer.py \
      --manifest    data/frames/frames_manifest.json \
      --output      data/llm_scores.json \
      --max_frames  3 \
      --model       claude-haiku-4-5-20251001
"""

import argparse
import base64
import json
import os
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm

import anthropic


SYSTEM_PROMPT = """You are a forensic deepfake detection expert. Analyze the provided face image and determine the probability that it is AI-generated or digitally manipulated.

Look for these deepfake indicators:
- Unnatural skin texture, smoothness, or blurring especially near face boundaries
- Inconsistent or implausible lighting and shadows on the face
- Eye or teeth rendering artifacts (glassy eyes, unnatural reflections)
- Asymmetric facial features or distortions around the jaw or hairline
- Color bleeding or halo artifacts at face-background boundaries
- GAN-typical artifacts: grid-like patterns, spectral noise

Respond ONLY with a valid JSON object and no other text:
{"fake_probability": <float 0.0-1.0>, "confidence": <float 0.0-1.0>, "reasoning": "<one sentence>"}

fake_probability: 1.0 = definitely AI-generated, 0.0 = definitely real
confidence: how certain you are (0=uncertain, 1=very certain)"""


def analyze_frame(client: anthropic.Anthropic, image_path: str, model: str) -> dict:
    """Send one frame to Claude vision and return a fake probability dict."""
    with open(image_path, "rb") as f:
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    ext = Path(image_path).suffix.lower()
    media_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

    response = client.messages.create(
        model=model,
        max_tokens=256,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                },
                {"type": "text", "text": "Analyze this image for deepfake artifacts."},
            ],
        }],
    )

    try:
        return json.loads(response.content[0].text.strip())
    except (json.JSONDecodeError, IndexError):
        return {"fake_probability": 0.5, "confidence": 0.0, "reasoning": "parse error"}


def analyze_video(
    client: anthropic.Anthropic,
    frame_paths: list[str],
    model: str,
    max_frames: int = 3,
    retry_delay: float = 0.5,
) -> dict:
    """Analyze up to max_frames from a video, return mean fake probability."""
    existing = [p for p in frame_paths if os.path.exists(p)]
    if not existing:
        return {"fake_probability": 0.5, "confidence": 0.0, "reasoning": "no frames", "per_frame": []}

    # Evenly sample across the video
    if len(existing) > max_frames:
        indices = [int(i * len(existing) / max_frames) for i in range(max_frames)]
        existing = [existing[i] for i in indices]

    per_frame = []
    for path in existing:
        try:
            result = analyze_frame(client, path, model)
            per_frame.append(result)
        except Exception as e:
            print(f"    LLM error on {path}: {e}")
            per_frame.append({"fake_probability": 0.5, "confidence": 0.0, "reasoning": str(e)})
        if retry_delay > 0:
            time.sleep(retry_delay)

    probs = [r.get("fake_probability", 0.5) for r in per_frame]
    confs = [r.get("confidence", 0.0) for r in per_frame]
    reasons = [r.get("reasoning", "") for r in per_frame]

    return {
        "fake_probability": float(np.mean(probs)),
        "confidence": float(np.mean(confs)),
        "reasoning": " | ".join(reasons),
        "per_frame": per_frame,
    }


def analyze_dataset(
    manifest_path: str,
    output_path: str,
    max_frames: int = 3,
    model: str = "claude-haiku-4-5-20251001",
    retry_delay: float = 0.5,
) -> dict:
    """
    Run LLM analysis on all videos in the manifest and save results to JSON.
    Result keys: video filename -> {fake_probability, confidence, reasoning, true_label, per_frame}
    """
    with open(manifest_path) as f:
        manifest = json.load(f)

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    results = {}
    for video_name, info in tqdm(manifest.items(), desc="LLM analysis"):
        frame_paths = info.get("frames", [])
        label = info.get("label", -1)

        result = analyze_video(client, frame_paths, model, max_frames, retry_delay)
        result["true_label"] = label
        results[video_name] = result

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Saved LLM scores -> {output_path}")
    print(f"  Videos analyzed : {len(results)}")

    labeled = [
        (v["fake_probability"], v["true_label"])
        for v in results.values()
        if v["true_label"] != -1
    ]
    if labeled:
        probs, labels = zip(*labeled)
        preds = [1 if p > 0.5 else 0 for p in probs]
        correct = sum(p == l for p, l in zip(preds, labels))
        print(f"  LLM zero-shot accuracy: {correct/len(labeled):.3f} ({correct}/{len(labeled)})")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze frames with Claude vision API")
    parser.add_argument("--manifest", required=True, help="Path to frames_manifest.json")
    parser.add_argument("--output", default="data/llm_scores.json")
    parser.add_argument("--max_frames", type=int, default=3, help="Frames to analyze per video")
    parser.add_argument(
        "--model",
        default="claude-haiku-4-5-20251001",
        help="Claude model ID (haiku=cheapest, sonnet=balanced, opus=best)",
    )
    parser.add_argument(
        "--retry_delay",
        type=float,
        default=0.5,
        help="Seconds to sleep between API calls for rate limiting",
    )
    args = parser.parse_args()

    analyze_dataset(args.manifest, args.output, args.max_frames, args.model, args.retry_delay)
