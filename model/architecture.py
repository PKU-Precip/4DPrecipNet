"""
3DPrecipNet -- network architecture (inference-only reference).

Provided for architectural transparency so that reviewers and the
community can verify the model design described in the paper.
Pre-trained weights are available for research purposes upon request
— contact ziqma@pku.edu.cn with a brief description of your use case.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List


# ─── config ───

@dataclass
class ModelConfig:
    n_max: int = 2748
    tbb_dim: int = 15           # 9 TBB channels + 6 geo features
    profile_dim: int = 72       # vertical levels (0–18 km, 250 m spacing)
    channels: List[int] = field(default_factory=lambda: [128, 256, 512, 1024])
    bottleneck_depth: int = 2
    n_head: int = 16
    enable_pwv_latent: bool = True
    pwv_dim: int = 18


# ─── building blocks ───

class _PrecipBlock3D(nn.Module):
    """3D-precipitation block: two 3×3 convolutions (BN + GELU after each)."""
    def __init__(self, c_in, c_out, c_mid=None):
        super().__init__()
        c_mid = c_mid or c_out
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_mid), nn.GELU(),
            nn.Conv2d(c_mid, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.GELU(),
        )
    def forward(self, x):
        return self.net(x)


class _Downsample(nn.Module):
    """MaxPool → 3D-precipitation block (one encoder stage)."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), _PrecipBlock3D(c_in, c_out))
    def forward(self, x):
        return self.pool_conv(x)


class _Upsample(nn.Module):
    """ConvTranspose → 3D-precipitation block (one decoder stage)."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.up   = nn.ConvTranspose2d(c_in, c_in // 2, kernel_size=2, stride=2)
        self.conv = _PrecipBlock3D(c_in, c_out)
    def forward(self, x, skip):
        x = self.up(x)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class _GlobalSelfAttention(nn.Module):
    """Global self-attention over spatial positions (bottleneck only)."""
    def __init__(self, dim, n_head):
        super().__init__()
        assert dim % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        qkv = self.qkv(tokens).reshape(B, H * W, 3, self.n_head, C // self.n_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return y


# ─── main network ───

class ThreeDPrecipNet(nn.Module):
    """
    Encoder–decoder with physically anchored global bottleneck for
    3-D precipitation profile estimation from geostationary TBB imagery.

    Architecture (see Fig. 1c in paper):
      Input projection → Thermodynamic encoder (×3 down)
      → Physically anchored global bottleneck (global self-attention)
      → Kinematics-driven decoder (×3 up)
      → Value head × Prob head → Final precipitation

    Input:  (B, tbb_dim, H, W)  normalised TBB + static geo-information
    Output: dict  {
        "precipitation" : (B, profile_dim, H, W),  -- final precipitation
        "value"         : (B, profile_dim, H, W),  -- precipitation value
        "prob_logits"   : (B, profile_dim, H, W),  -- precipitation probability
        "pwv_pred"      : (B, pwv_dim, H', W'),    -- precipitable vapor water
    }
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        ch = cfg.channels

        # ── input projection ──
        self.input_proj = _PrecipBlock3D(cfg.tbb_dim, ch[0])

        # ── thermodynamic encoder (×3 down-sampling) ──
        self.enc1 = _Downsample(ch[0], ch[1])
        self.enc2 = _Downsample(ch[1], ch[2])
        self.enc3 = _Downsample(ch[2], ch[3])

        # ── physically anchored global bottleneck ──
        self.bottleneck_norm = nn.LayerNorm(ch[3])
        self.bottleneck_attn = _GlobalSelfAttention(ch[3], cfg.n_head)
        self.bottleneck_conv = nn.Sequential(
            *[_PrecipBlock3D(ch[3], ch[3]) for _ in range(cfg.bottleneck_depth)]
        )

        # ── kinematics-driven decoder (×3 up-sampling) ──
        self.dec3 = _Upsample(ch[3], ch[2])
        self.dec2 = _Upsample(ch[2], ch[1])
        self.dec1 = _Upsample(ch[1], ch[0])

        # ── heads ──
        self.head_value = nn.Conv2d(ch[0], cfg.profile_dim, 1)   # precipitation value
        self.head_prob  = nn.Conv2d(ch[0], cfg.profile_dim, 1)   # precipitation probability

        # ── PWV head (auxiliary, from bottleneck features) ──
        if cfg.enable_pwv_latent:
            self.head_pwv = nn.Sequential(
                _PrecipBlock3D(ch[3], 64),
                nn.Conv2d(64, cfg.pwv_dim, 1),
            )
        else:
            self.head_pwv = None

    def forward(self, x):
        # ── input projection ──
        s0 = self.input_proj(x)

        # ── thermodynamic encoder ──
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        # ── physically anchored global bottleneck (residual) ──
        s3 = s3 + self.bottleneck_attn(
            self.bottleneck_norm(s3.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        )
        bn = self.bottleneck_conv(s3)

        # ── kinematics-driven decoder ──
        d = self.dec3(bn, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)

        # ── heads ──
        value = self.head_value(d)                    # precipitation value
        prob_logits = self.head_prob(d)               # precipitation probability (logits)
        precipitation = value * torch.sigmoid(prob_logits)  # final precipitation

        out = {
            "precipitation": precipitation,
            "value":         value,
            "prob_logits":   prob_logits,
        }
        if self.head_pwv is not None:
            out["pwv_pred"] = self.head_pwv(bn)       # precipitable vapor water
        return out
