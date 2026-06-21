"""
train_temporal.py
-----------------
Two-stage training for TemporalDeepfakeDetector.

  Stage 1  (epochs 1 -> warmup_epochs):
    CNN backbone frozen.  Only the projection + temporal head trains.
    High LR (default 1e-3) -> fast convergence on the temporal signal.

  Stage 2  (epochs warmup_epochs+1 -> total_epochs):
    Last 3 backbone blocks unfrozen.  End-to-end fine-tuning.
    Backbone LR is 10× lower than head LR to avoid clobbering
    ImageNet features.

Checkpoints are saved whenever validation log loss improves.
Log loss is the Kaggle DFDC leaderboard metric.

Usage:
  python train_temporal.py \\
      --manifest    data/frames/frames_manifest.json \\
      --output_dir  data/models \\
      --num_frames  16 \\
      --backbone    efficientnet_b0 \\
      --temporal    transformer \\
      --epochs      20 \\
      --warmup_epochs 5 \\
      --batch_size  8 \\
      --device      cuda
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from sklearn.metrics import log_loss, roc_auc_score

from dataset import DFDCVideoDataset
from temporal_model import TemporalDeepfakeDetector


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict:
    """One pass over the validation loader. Returns log_loss, auc, accuracy."""
    model.eval()
    all_probs: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            logits = model(frames)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            # De-smooth labels for metric computation
            hard_labels = (labels.numpy() > 0.5).astype(int).tolist()
            all_probs.extend(probs)
            all_labels.extend(hard_labels)

    probs_arr = np.array(all_probs)
    labels_arr = np.array(all_labels)

    ll = log_loss(labels_arr, probs_arr)
    auc = (
        roc_auc_score(labels_arr, probs_arr)
        if len(np.unique(labels_arr)) > 1 else float("nan")
    )
    acc = ((probs_arr > 0.5).astype(int) == labels_arr).mean()
    return {"log_loss": float(ll), "auc": float(auc), "accuracy": float(acc)}


# ── Optimizer factory ──────────────────────────────────────────────────────────

def build_optimizer(
    model: TemporalDeepfakeDetector,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """
    Two parameter groups:
      - backbone params (requires_grad=True only after unfreeze): lr * 0.1
      - everything else: head_lr
    """
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    other_params = [
        p for name, p in model.named_parameters()
        if "backbone" not in name and p.requires_grad
    ]
    groups = [{"params": other_params, "lr": head_lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": head_lr * 0.1})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


# ── Main training function ─────────────────────────────────────────────────────

def train(
    manifest_path: str,
    output_dir: str,
    num_frames: int,
    image_size: int,
    backbone: str,
    temporal: str,
    num_heads: int,
    num_layers: int,
    proj_dim: int,
    dropout: float,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    val_split: float,
    num_workers: int,
    device: str,
) -> float:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Build datasets ────────────────────────────────────────────────────────
    train_ds_full = DFDCVideoDataset(
        manifest_path, num_frames=num_frames, image_size=image_size,
        augment=True, device=device,
    )
    val_ds_full = DFDCVideoDataset(
        manifest_path, num_frames=num_frames, image_size=image_size,
        augment=False, device=device,
    )

    n_total = len(train_ds_full)
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val

    # Split indices (same split applied to both augmented and clean copies)
    generator = torch.Generator().manual_seed(42)
    train_subset_aug, val_subset_aug = random_split(
        train_ds_full, [n_train, n_val], generator=generator
    )
    train_indices = train_subset_aug.indices
    val_indices   = val_subset_aug.indices

    train_loader = DataLoader(
        Subset(train_ds_full, train_indices),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        Subset(val_ds_full, val_indices),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )
    print(f"Dataset: {n_train} train | {n_val} val  (manifest: {manifest_path})")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TemporalDeepfakeDetector(
        backbone=backbone,
        temporal=temporal,
        num_frames=num_frames,
        proj_dim=proj_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        freeze_backbone=True,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total | {trainable:,} trainable (backbone frozen)")

    # ── Loss, optimizer, scheduler ────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, head_lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_ll = float("inf")
    best_epoch = 0
    history: list[dict] = []

    # ── Training loop ──────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):

        # Stage 2: unfreeze backbone blocks after warm-up
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone(last_n_blocks=3)
            optimizer = build_optimizer(model, head_lr=lr * 0.1, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - warmup_epochs
            )
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n[Epoch {epoch}] Stage 2 — backbone unfreeze: {trainable:,} trainable params")

        # ── Train one epoch ───────────────────────────────────────────────────
        model.train()
        t0 = time.time()
        epoch_loss = 0.0

        for frames, labels in train_loader:
            frames = frames.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(frames)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(labels)

        epoch_loss /= n_train
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────────
        val = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={epoch_loss:.4f}  "
            f"val_log_loss={val['log_loss']:.4f}  "
            f"val_auc={val['auc']:.4f}  "
            f"val_acc={val['accuracy']:.4f}  "
            f"({elapsed:.0f}s)"
        )

        history.append({"epoch": epoch, "train_loss": round(epoch_loss, 5), **val})

        # ── Save best checkpoint ──────────────────────────────────────────────
        if val["log_loss"] < best_ll:
            best_ll = val["log_loss"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_log_loss": val["log_loss"],
                    "config": {
                        "backbone": backbone,
                        "temporal": temporal,
                        "num_frames": num_frames,
                        "image_size": image_size,
                        "proj_dim": proj_dim,
                        "num_heads": num_heads,
                        "num_layers": num_layers,
                        "dropout": dropout,
                    },
                },
                output_dir / "temporal_best.pt",
            )

    print(f"\nBest: epoch {best_epoch}  val log loss = {best_ll:.4f}")
    with open(output_dir / "temporal_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return best_ll


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train temporal deepfake detector")
    parser.add_argument("--manifest",       required=True,      help="frames_manifest.json")
    parser.add_argument("--output_dir",     default="data/models")
    parser.add_argument("--num_frames",     type=int,   default=16,   help="Frames per video (T)")
    parser.add_argument("--image_size",     type=int,   default=224)
    parser.add_argument("--backbone",       default="efficientnet_b0",
                        choices=["efficientnet_b0", "efficientnet_b3"])
    parser.add_argument("--temporal",       default="transformer",
                        choices=["transformer", "lstm"])
    parser.add_argument("--num_heads",      type=int,   default=8)
    parser.add_argument("--num_layers",     type=int,   default=4)
    parser.add_argument("--proj_dim",       type=int,   default=512)
    parser.add_argument("--dropout",        type=float, default=0.3)
    parser.add_argument("--epochs",         type=int,   default=20)
    parser.add_argument("--warmup_epochs",  type=int,   default=5,
                        help="Epochs with frozen backbone before stage-2 fine-tune")
    parser.add_argument("--batch_size",     type=int,   default=8)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--weight_decay",   type=float, default=1e-4)
    parser.add_argument("--val_split",      type=float, default=0.15)
    parser.add_argument("--num_workers",    type=int,   default=4)
    parser.add_argument("--device",         default="cuda",
                        choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    train(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        image_size=args.image_size,
        backbone=args.backbone,
        temporal=args.temporal,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        num_workers=args.num_workers,
        device=args.device,
    )
