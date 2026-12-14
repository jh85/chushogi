"""AlphaZero networks for chu shogi (PyTorch).

Three parameter-matched (~5.20M params) backbones sharing the exact same
(B, 82, 12, 12) input planes and factored policy/value heads:

  1. ChuNet (`arch="transformer"`, 5,198,795 params):
     JHBR3-BT4-style pre-norm Transformer over the 144 board squares.
  2. ChuResNet (`arch="resnet"`, 5,216,635 params):
     Pre-activation 2D SE-ResNet over the 12x12 board.
  3. ChuFCNet (`arch="fc"`, 5,182,651 params):
     All-FC (MLP-Mixer style) network using only linear layers for both
     cross-square spatial mixing and per-square channel mixing.

Policy layout (50,688): [from-to 20,736 | from-to-promote 20,736 |
double-move 9,216], matching src/az/encode.cpp.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD = 144
NUM_PLANES = 82
POLICY_MOVE = BOARD * BOARD
POLICY_DOUBLE = BOARD * 64
POLICY_SIZE = 2 * POLICY_MOVE + POLICY_DOUBLE
ARCHS = ("transformer", "resnet", "fc")


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult=4):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.RMSNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(),
                                 nn.Linear(ffn_mult * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.n2(x))
        return x


class ChuNet(nn.Module):
    def __init__(self, d_model=256, blocks=6, heads=8):
        super().__init__()
        self.model_config = {
            "arch": "transformer",
            "d_model": d_model,
            "blocks": blocks,
            "heads": heads,
        }
        self.embed = nn.Linear(NUM_PLANES, d_model)
        self.pos = nn.Parameter(torch.randn(1, BOARD, d_model) * 0.02)
        self.trunk = nn.ModuleList(Block(d_model, heads)
                                   for _ in range(blocks))
        self.norm = nn.RMSNorm(d_model)
        self.q1 = nn.Linear(d_model, 64)
        self.k1 = nn.Linear(d_model, 64)
        self.q2 = nn.Linear(d_model, 64)
        self.k2 = nn.Linear(d_model, 64)
        self.dbl = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(),
                                 nn.Linear(128, 64))
        self.vpool = nn.Linear(d_model, 8)
        self.vfc = nn.Sequential(nn.Linear(8 * BOARD, 256), nn.GELU(),
                                 nn.Linear(256, 3))

    def forward(self, planes):
        """planes: (B, 82, 12, 12) -> (policy logits (B, 50688), wdl (B, 3))."""
        b = planes.shape[0]
        x = planes.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)  # B,144,82
        x = self.embed(x) + self.pos
        for blk in self.trunk:
            x = blk(x)
        x = self.norm(x)
        m1 = torch.matmul(self.q1(x), self.k1(x).transpose(1, 2))  # B,144,144
        m2 = torch.matmul(self.q2(x), self.k2(x).transpose(1, 2))
        dbl = self.dbl(x)                                          # B,144,64
        policy = torch.cat([m1.reshape(b, -1), m2.reshape(b, -1),
                            dbl.reshape(b, -1)], dim=1)
        v = self.vpool(x).reshape(b, 8 * BOARD)
        wdl = self.vfc(v)
        return policy, wdl


class ResBlock(nn.Module):
    def __init__(self, channels, se_channels=16):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3,
                               padding=1, bias=False)
        self.se = (nn.Sequential(nn.Linear(channels, se_channels), nn.GELU(),
                                 nn.Linear(se_channels, channels), nn.Sigmoid())
                   if se_channels > 0 else None)

    def forward(self, x):
        h = self.conv1(F.gelu(self.bn1(x)))
        h = self.conv2(F.gelu(self.bn2(h)))
        if self.se is not None:
            scale = self.se(h.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
            h = h * scale
        return x + h


class ChuResNet(nn.Module):
    """Pre-activation 2D SE-ResNet over the 12x12 board (~5.22M params)."""

    def __init__(self, channels=192, blocks=7, se_channels=16):
        super().__init__()
        self.channels = channels
        self.model_config = {
            "arch": "resnet",
            "channels": channels,
            "blocks": blocks,
            "se_channels": se_channels,
        }
        self.stem = nn.Conv2d(NUM_PLANES, channels, kernel_size=3,
                              padding=1, bias=False)
        self.trunk = nn.ModuleList(ResBlock(channels, se_channels)
                                   for _ in range(blocks))
        self.norm = nn.BatchNorm2d(channels)
        self.q1 = nn.Linear(channels, 64)
        self.k1 = nn.Linear(channels, 64)
        self.q2 = nn.Linear(channels, 64)
        self.k2 = nn.Linear(channels, 64)
        self.dbl = nn.Sequential(nn.Linear(channels, 128), nn.GELU(),
                                 nn.Linear(128, 64))
        self.vpool = nn.Linear(channels, 8)
        self.vfc = nn.Sequential(nn.Linear(8 * BOARD, 256), nn.GELU(),
                                 nn.Linear(256, 3))

    def forward(self, planes):
        """planes: (B, 82, 12, 12) -> (policy logits (B, 50688), wdl (B, 3))."""
        b = planes.shape[0]
        h = self.stem(planes)
        for blk in self.trunk:
            h = blk(h)
        h = F.gelu(self.norm(h))
        x = h.reshape(b, self.channels, BOARD).permute(0, 2, 1)    # B,144,C
        m1 = torch.matmul(self.q1(x), self.k1(x).transpose(1, 2))  # B,144,144
        m2 = torch.matmul(self.q2(x), self.k2(x).transpose(1, 2))
        dbl = self.dbl(x)                                          # B,144,64
        policy = torch.cat([m1.reshape(b, -1), m2.reshape(b, -1),
                            dbl.reshape(b, -1)], dim=1)
        v = self.vpool(x).reshape(b, 8 * BOARD)
        wdl = self.vfc(v)
        return policy, wdl


class FCBlock(nn.Module):
    def __init__(self, d, token_dim=512, channel_dim=1024):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.token_mlp = nn.Sequential(nn.Linear(BOARD, token_dim), nn.GELU(),
                                       nn.Linear(token_dim, BOARD))
        self.n2 = nn.RMSNorm(d)
        self.channel_mlp = nn.Sequential(nn.Linear(d, channel_dim), nn.GELU(),
                                         nn.Linear(channel_dim, d))

    def forward(self, x):
        h = self.n1(x).transpose(1, 2)             # B, d, 144
        x = x + self.token_mlp(h).transpose(1, 2)  # B, 144, d
        x = x + self.channel_mlp(self.n2(x))       # B, 144, d
        return x


class ChuFCNet(nn.Module):
    """All-FC (MLP-Mixer style) network over the 144 squares (~5.18M params)."""

    def __init__(self, d_model=256, blocks=7, token_dim=512, channel_dim=1024):
        super().__init__()
        self.model_config = {
            "arch": "fc",
            "d_model": d_model,
            "blocks": blocks,
            "token_dim": token_dim,
            "channel_dim": channel_dim,
        }
        self.embed = nn.Linear(NUM_PLANES, d_model)
        self.pos = nn.Parameter(torch.randn(1, BOARD, d_model) * 0.02)
        self.trunk = nn.ModuleList(FCBlock(d_model, token_dim, channel_dim)
                                   for _ in range(blocks))
        self.norm = nn.RMSNorm(d_model)
        self.q1 = nn.Linear(d_model, 64)
        self.k1 = nn.Linear(d_model, 64)
        self.q2 = nn.Linear(d_model, 64)
        self.k2 = nn.Linear(d_model, 64)
        self.dbl = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(),
                                 nn.Linear(128, 64))
        self.vpool = nn.Linear(d_model, 8)
        self.vfc = nn.Sequential(nn.Linear(8 * BOARD, 256), nn.GELU(),
                                 nn.Linear(256, 3))

    def forward(self, planes):
        """planes: (B, 82, 12, 12) -> (policy logits (B, 50688), wdl (B, 3))."""
        b = planes.shape[0]
        x = planes.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)  # B,144,82
        x = self.embed(x) + self.pos
        for blk in self.trunk:
            x = blk(x)
        x = self.norm(x)
        m1 = torch.matmul(self.q1(x), self.k1(x).transpose(1, 2))  # B,144,144
        m2 = torch.matmul(self.q2(x), self.k2(x).transpose(1, 2))
        dbl = self.dbl(x)                                          # B,144,64
        policy = torch.cat([m1.reshape(b, -1), m2.reshape(b, -1),
                            dbl.reshape(b, -1)], dim=1)
        v = self.vpool(x).reshape(b, 8 * BOARD)
        wdl = self.vfc(v)
        return policy, wdl


def default_model_config(arch="transformer"):
    if arch == "transformer":
        return {"arch": "transformer", "d_model": 256, "blocks": 6, "heads": 8}
    if arch == "resnet":
        return {"arch": "resnet", "channels": 192, "blocks": 7, "se_channels": 16}
    if arch == "fc":
        return {"arch": "fc", "d_model": 256, "blocks": 7,
                "token_dim": 512, "channel_dim": 1024}
    raise ValueError(f"unknown model architecture: {arch!r}")


def build_model(arch="transformer", **kwargs):
    cfg = default_model_config(arch)
    for key in cfg:
        if key != "arch" and kwargs.get(key) is not None:
            cfg[key] = kwargs[key]
    if arch == "transformer":
        return ChuNet(d_model=cfg["d_model"], blocks=cfg["blocks"],
                      heads=cfg["heads"])
    if arch == "resnet":
        return ChuResNet(channels=cfg["channels"], blocks=cfg["blocks"],
                         se_channels=cfg["se_channels"])
    if arch == "fc":
        return ChuFCNet(d_model=cfg["d_model"], blocks=cfg["blocks"],
                        token_dim=cfg["token_dim"],
                        channel_dim=cfg["channel_dim"])
    raise ValueError(f"unknown model architecture: {arch!r}")


def model_config_from_checkpoint(state, fallback_arch="transformer"):
    if isinstance(state, dict) and isinstance(state.get("model_config"), dict):
        mc = state["model_config"]
        arch = mc.get("arch", fallback_arch)
        cfg = default_model_config(arch)
        for key in cfg:
            if key != "arch" and key in mc and mc[key] is not None:
                cfg[key] = mc[key]
        return cfg
    raw_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    arch = raw_cfg.get("arch", fallback_arch)
    cfg = default_model_config(arch)
    for key in cfg:
        if key != "arch" and key in raw_cfg and raw_cfg[key] is not None:
            cfg[key] = raw_cfg[key]
    return cfg


def load_model_from_checkpoint(state, device="cpu", fallback_arch="transformer"):
    cfg = model_config_from_checkpoint(state, fallback_arch=fallback_arch)
    net = build_model(**cfg).to(device)
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    net.load_state_dict(weights)
    return net, cfg


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


def unpack_batch(raw, progress):
    """Bit-packed planes -> torch tensor (B, 82, 12, 12).

    raw: bytes, B * (81*144/8); progress: float array of B (ply/1000).
    """
    import numpy as np
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    b = bits.size // (81 * BOARD)
    planes = np.zeros((b, NUM_PLANES, 12, 12), dtype=np.float32)
    planes[:, :81] = bits.reshape(b, 81, 12, 12)
    planes[:, 81] = np.asarray(progress, dtype=np.float32)[:, None, None]
    return torch.from_numpy(planes)
