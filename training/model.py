"""DaredevilNet: 1-D range-axis U-Net with IMU FiLM conditioning and distributional heads.

Input  acoustic [B, 4K, R]  K stacked frames x {left abs, right abs, left diff, right diff}
       aux      [B, A]      IMU features + polarity + emitter code (daredevil.neural.aux_features)
Output logits   [B, 3, R+1] per target (left wall, right wall, front): R range bins + "absent"

Design choices
* Convolutions run along *range* with the time history folded into channels:
  echo structure is translation-equivariant in range (a wall at 1.0 m and at
  1.5 m look alike, shifted), so convolutions generalise across distances,
  while the K-frame stack lets the net see motion (approach, sway, Doppler
  alternation between up/down sweeps) without a recurrent state.
* The two microphones stay as separate channels, so the inter-microphone
  delay (the left/right cue) is directly visible to the first convolution.
* FiLM (per-channel scale/shift from the IMU vector) at the bottleneck lets
  walking speed / turning / orientation modulate interpretation, e.g. "an echo
  whose range does not shrink while I walk is body clutter".
* Per-bin logits keep the U-Net's spatial precision; the "absent" logit comes
  from a pooled global descriptor (an obstacle-free view is a global property).
~0.43 M parameters; the ONNX graph replica in tools/onnx_proxy.py runs in ~0.9 ms (p50) on a 2-core
cloud CPU with ONNX Runtime.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin: int, cout: int, k: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=stride, padding=(k // 2) * dilation, dilation=dilation, bias=False),
        nn.BatchNorm1d(cout),
        nn.GELU(),
    )


class DaredevilNet(nn.Module):
    def __init__(self, history: int = 8, n_bins: int = 160, aux_dim: int = 10, width: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        w = width
        self.n_bins = n_bins
        self.stem = conv_block(4 * history, w, 7)
        self.enc1 = conv_block(w, w, 5)
        self.down1 = conv_block(w, 2 * w, 5, stride=2)            # R/2
        self.down2 = conv_block(2 * w, 2 * w, 5, stride=2)        # R/4
        self.film = nn.Linear(aux_dim, 4 * w)                     # gamma, beta for 2w channels
        self.mid1 = conv_block(2 * w, 2 * w, 3, dilation=2)
        self.mid2 = conv_block(2 * w, 2 * w, 3, dilation=4)
        self.up1 = conv_block(4 * w, 2 * w, 3)                    # concat skip from down1
        self.up2 = conv_block(3 * w, w, 3)                        # concat skip from enc1
        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv1d(w, 3, 1)
        self.absent = nn.Sequential(nn.Linear(4 * w + aux_dim, 2 * w), nn.GELU(), nn.Linear(2 * w, 3))

    def forward(self, acoustic: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        x0 = self.enc1(self.stem(acoustic))                       # [B, w, R]
        x1 = self.down1(x0)                                       # [B, 2w, R/2]
        x2 = self.down2(x1)                                       # [B, 2w, R/4]
        gamma, beta = self.film(aux).chunk(2, dim=1)
        x2 = x2 * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        x2 = self.mid2(self.mid1(x2)) + x2
        g = torch.cat([x2.mean(-1), x2.amax(-1), aux], dim=1)
        u1 = self.up1(torch.cat([F.interpolate(x2, scale_factor=2, mode="nearest"), x1], 1))
        u2 = self.up2(torch.cat([F.interpolate(u1, scale_factor=2, mode="nearest"), x0], 1))
        per_bin = self.head(self.drop(u2))                        # [B, 3, R]
        absent = self.absent(g).unsqueeze(-1)                     # [B, 3, 1]
        return torch.cat([per_bin, absent], dim=-1)               # [B, 3, R+1]


def soft_targets(dist: torch.Tensor, present: torch.Tensor, n_bins: int, bin_m: float,
                 sigma_bins: float = 1.5) -> torch.Tensor:
    """Gaussian-smoothed categorical targets [B, 3, R+1] (last class = absent)."""
    centers = (torch.arange(n_bins, device=dist.device, dtype=dist.dtype) + 0.5) * bin_m
    d = dist.clamp(0, n_bins * bin_m).unsqueeze(-1)
    t = torch.exp(-0.5 * ((centers - d) / (sigma_bins * bin_m)) ** 2)
    t = t / t.sum(-1, keepdim=True).clamp_min(1e-9)
    absent = torch.zeros_like(dist).unsqueeze(-1)
    tgt = torch.cat([t, absent], -1)
    off = torch.zeros_like(tgt)
    off[..., -1] = 1.0
    return torch.where(present.unsqueeze(-1), tgt, off)


def distribution_loss(logits: torch.Tensor, dist: torch.Tensor, present: torch.Tensor, valid: torch.Tensor,
                      bin_m: float, weights=(1.0, 1.0, 1.5)) -> torch.Tensor:
    """Soft-label cross-entropy per target, masked where the pseudo-label is unreliable."""
    n_bins = logits.shape[-1] - 1
    tgt = soft_targets(torch.nan_to_num(dist, nan=0.0), present, n_bins, bin_m)
    logp = F.log_softmax(logits, -1)
    ce = -(tgt * logp).sum(-1)                                    # [B, 3]
    w = torch.tensor(weights, device=logits.device, dtype=logits.dtype)
    m = valid.to(logits.dtype)
    return (ce * m * w).sum() / (m * w).sum().clamp_min(1.0)


def decode(logits: torch.Tensor, bin_m: float, window: int = 6):
    """Torch twin of daredevil.neural.decode_logits (presence, local soft-argmax distance, sigma)."""
    p = logits.softmax(-1)
    presence = 1 - p[..., -1]
    pb = p[..., :-1]
    n = pb.shape[-1]
    centers = (torch.arange(n, device=logits.device, dtype=logits.dtype) + 0.5) * bin_m
    k = pb.argmax(-1, keepdim=True)
    idx = torch.arange(n, device=logits.device).view(*([1] * (pb.dim() - 1)), n)
    mask = (idx - k).abs() <= window
    w = pb * mask
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    mu = (w * centers).sum(-1)
    var = (w * (centers - mu.unsqueeze(-1)) ** 2).sum(-1) + bin_m ** 2 / 12
    return presence, mu, var.sqrt()
