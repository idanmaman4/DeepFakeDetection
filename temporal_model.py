"""
temporal_model.py
-----------------
End-to-end temporal deepfake detector.

Pipeline:
  frames (B, T, 3, H, W)
    ↓  EfficientNet-B0/B3 backbone  (shared weights, applied per frame)
  embeddings (B, T, feat_dim)
    ↓  linear projection  →  (B, T, proj_dim)
    ↓  Temporal model:
          Transformer Encoder with learnable [CLS] token   — OR —
          Bidirectional LSTM + mean pool
    ↓  pooled feature  (B, proj_dim)
    ↓  classifier head
  logit  (B,)   →   sigmoid   →   fake probability

The backbone is frozen by default (stage-1 training).
Call unfreeze_backbone(last_n_blocks) to enable end-to-end fine-tuning.
"""

import math
import torch
import torch.nn as nn
import torchvision.models as models


_BACKBONES: dict[str, tuple] = {
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        1280,
    ),
    "efficientnet_b3": (
        models.efficientnet_b3,
        models.EfficientNet_B3_Weights.IMAGENET1K_V1,
        1536,
    ),
}


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TemporalDeepfakeDetector(nn.Module):
    """
    Args:
        backbone:        "efficientnet_b0" | "efficientnet_b3"
        temporal:        "transformer" | "lstm"
        num_frames:      fixed sequence length T
        proj_dim:        inner hidden dimension after projection
        num_heads:       attention heads (transformer only)
        num_layers:      encoder depth (transformer) or stacked layers (lstm)
        dropout:         applied throughout
        freeze_backbone: start with backbone frozen (recommended for stage-1)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        temporal: str = "transformer",
        num_frames: int = 16,
        proj_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.3,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"backbone must be one of {list(_BACKBONES)}, got '{backbone}'")
        if temporal not in ("transformer", "lstm"):
            raise ValueError(f"temporal must be 'transformer' or 'lstm', got '{temporal}'")

        self.temporal_type = temporal
        self.num_frames = num_frames

        # ── CNN Backbone ───────────────────────────────────────────────────────
        model_fn, weights, feat_dim = _BACKBONES[backbone]
        base = model_fn(weights=weights)
        self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
        self.feat_dim = feat_dim

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # ── Frame-level projection  feat_dim → proj_dim ───────────────────────
        self.projection = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Temporal Module ────────────────────────────────────────────────────
        if temporal == "transformer":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, proj_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            self.pos_enc = PositionalEncoding(proj_dim, max_len=num_frames + 1, dropout=dropout)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=proj_dim,
                nhead=num_heads,
                dim_feedforward=proj_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,   # pre-norm → more stable training
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        else:  # lstm
            self.lstm = nn.LSTM(
                proj_dim,
                proj_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.lstm_down = nn.Linear(proj_dim * 2, proj_dim)

        # ── Classification Head ────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 1),
        )

    # ── Public helpers ─────────────────────────────────────────────────────────

    def unfreeze_backbone(self, last_n_blocks: int = 3) -> None:
        """Unfreeze the last N feature blocks for stage-2 end-to-end fine-tuning."""
        blocks = list(self.backbone[0].children())   # backbone[0] = features
        for blk in blocks[-last_n_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True

    # ── Forward ────────────────────────────────────────────────────────────────

    def _encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, C, H, W) → projected (B, T, proj_dim)"""
        B, T, C, H, W = frames.shape
        flat = frames.view(B * T, C, H, W)

        grad_enabled = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(grad_enabled):
            feats = self.backbone(flat)           # (B*T, feat_dim)

        feats = feats.view(B, T, self.feat_dim)
        return self.projection(feats)             # (B, T, proj_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames : (B, T, 3, H, W)  float32, ImageNet-normalised
        returns: (B,) logits — apply torch.sigmoid() to get fake probabilities
        """
        seq = self._encode_frames(frames)         # (B, T, proj_dim)

        if self.temporal_type == "transformer":
            B = seq.size(0)
            cls = self.cls_token.expand(B, -1, -1)
            seq = torch.cat([cls, seq], dim=1)    # (B, T+1, proj_dim)
            seq = self.pos_enc(seq)
            seq = self.transformer(seq)            # (B, T+1, proj_dim)
            pooled = seq[:, 0]                     # CLS token output

        else:  # lstm
            out, _ = self.lstm(seq)               # (B, T, proj_dim*2)
            out = self.lstm_down(out)             # (B, T, proj_dim)
            pooled = out.mean(dim=1)              # mean pool over time

        return self.head(pooled).squeeze(-1)       # (B,)
