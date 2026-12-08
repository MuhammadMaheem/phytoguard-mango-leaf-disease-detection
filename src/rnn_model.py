"""Spatial Bidirectional GRU + Additive Attention RNN for Plant Leaf Disease Classification."""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class AdditiveAttentionPool(nn.Module):
    """Learnable attention pooling over temporal/spatial RNN hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: [B, T, H]
        scores = self.attn(h).squeeze(-1)  # [B, T]
        weights = torch.softmax(scores, dim=1)  # [B, T]
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # [B, H]
        return context, weights


class SpatialLeafBiGRU(nn.Module):
    """2-Layer Bidirectional GRU with Attention Pooling over 14-step leaf scan sequences."""

    def __init__(
        self,
        input_dim: int = 576,
        proj_dim: int = 256,
        hidden_size: int = 160,
        num_layers: int = 2,
        num_classes: int = 8,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
        )
        self.bigru = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        rnn_out_dim = hidden_size * 2
        self.norm = nn.LayerNorm(rnn_out_dim)
        self.attn_pool = AdditiveAttentionPool(rnn_out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_out_dim * 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_attention(x)[0]

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, attention weights over the 14 scan steps)."""
        # x: [B, 14, 576]
        z = self.input_proj(x)
        h, _ = self.bigru(z)
        h = self.norm(h)
        attn_ctx, weights = self.attn_pool(h)
        mean_ctx = h.mean(dim=1)
        combined = torch.cat([attn_ctx, mean_ctx], dim=1)
        return self.classifier(combined), weights


def train_spatial_rnn(
    X_train_seq: np.ndarray,
    y_train: np.ndarray,
    X_val_seq: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    restore_best: bool = True,
    log_every: int = 5,
) -> Tuple[SpatialLeafBiGRU, Dict[str, List[float]], Dict[str, np.ndarray]]:
    """Train SpatialLeafBiGRU for exactly `epochs` epochs (AdamW + cosine LR decay).

    There is no early stopping: the assignment requires at least 50 epochs. With
    `restore_best` the weights of the lowest-validation-loss epoch are returned;
    cross-validation turns it off so the scored fold never picks its own weights.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Standardize sequence features using training statistics only (prevent leakage)
    seq_mean = X_train_seq.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = (X_train_seq.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

    X_tr = (X_train_seq - seq_mean) / seq_std
    X_va = (X_val_seq - seq_mean) / seq_std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_val).long()),
        batch_size=batch_size,
        shuffle=False,
    )

    model = SpatialLeafBiGRU(
        input_dim=X_train_seq.shape[-1],
        num_classes=num_classes,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            # Light Gaussian noise augmentation on embeddings for better generalization
            xb_noisy = xb + 0.03 * torch.randn_like(xb)
            logits = model(xb_noisy)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += len(yb)

        scheduler.step()

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                va_correct += int((logits.argmax(dim=1) == yb).sum().item())
                va_total += len(yb)

        tr_loss = tr_loss_sum / tr_total
        va_loss = va_loss_sum / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total

        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(va_acc, 5))
        history["lr"].append(round(float(optimizer.param_groups[0]["lr"]), 6))

        if epoch % log_every == 0 or epoch == 1:
            print(
                f"[RNN BiGRU] Epoch {epoch:02d}/{epochs} | "
                f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} acc={va_acc:.4f}"
            )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    if restore_best:
        model.load_state_dict(best_state)
        print(f"[RNN BiGRU] Ran {epochs} epochs; kept weights from epoch {best_epoch}.")
    model.eval()
    history["best_epoch"] = best_epoch
    norm_stats = {"mean": seq_mean, "std": seq_std}
    return model, history, norm_stats


@torch.no_grad()
def predict_proba_rnn(
    model: SpatialLeafBiGRU,
    X_seq: np.ndarray,
    norm_stats: Dict[str, np.ndarray],
    batch_size: int = 128,
) -> np.ndarray:
    """Return softmax class probabilities for spatial sequence inputs."""
    model.eval()
    X_norm = (X_seq - norm_stats["mean"]) / norm_stats["std"]
    probs_list = []
    for start in range(0, len(X_norm), batch_size):
        xb = torch.from_numpy(X_norm[start : start + batch_size])
        logits = model(xb)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
    return np.vstack(probs_list)
