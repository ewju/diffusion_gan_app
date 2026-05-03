"""
Чекпоинты из src/notebooks/mask2img_training_fixed.ipynb: ConditionalEpsilonUNet + GaussianDiffusion (DDPM).
Формат torch.save: unet, unet_ema, disc, class_names, image_size, t_steps, ...
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_group_norm(ch: int, max_groups: int = 32) -> nn.GroupNorm:
    groups = min(max_groups, ch)
    while ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    if half == 0:
        return t.float()[:, None]
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = safe_group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, out_ch * 2))
        self.norm2 = safe_group_norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(emb).chunk(2, dim=1)
        h = self.norm2(h)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConditionalEpsilonUNet(nn.Module):
    def __init__(self, time_dim: int, num_classes: int, base: int):
        super().__init__()
        self.time_dim = time_dim
        self.num_classes = num_classes

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.class_emb = nn.Embedding(num_classes, time_dim)

        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.in_conv = nn.Conv2d(3, c1, 3, padding=1)

        self.enc1 = ResBlock(c1, c1, time_dim)
        self.down1 = Downsample(c1)

        self.enc2 = ResBlock(c1, c2, time_dim)
        self.down2 = Downsample(c2)

        self.enc3 = ResBlock(c2, c3, time_dim)
        self.down3 = Downsample(c3)

        self.enc4 = ResBlock(c3, c4, time_dim)
        self.down4 = Downsample(c4)

        self.mid1 = ResBlock(c4, c4, time_dim)
        self.mid2 = ResBlock(c4, c4, time_dim)

        self.up4 = Upsample(c4)
        self.dec4 = ResBlock(c4 + c4, c4, time_dim)

        self.up3 = Upsample(c4)
        self.dec3 = ResBlock(c4 + c3, c3, time_dim)

        self.up2 = Upsample(c3)
        self.dec2 = ResBlock(c3 + c2, c2, time_dim)

        self.up1 = Upsample(c2)
        self.dec1 = ResBlock(c2 + c1, c1, time_dim)

        self.out = nn.Sequential(
            safe_group_norm(c1),
            nn.SiLU(),
            nn.Conv2d(c1, 3, 1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_time_embedding(t, self.time_dim)
        emb = self.time_mlp(emb) + self.class_emb(y)

        h1 = self.enc1(self.in_conv(x), emb)
        h2 = self.enc2(self.down1(h1), emb)
        h3 = self.enc3(self.down2(h2), emb)
        h4 = self.enc4(self.down3(h3), emb)

        b = self.down4(h4)
        b = self.mid2(self.mid1(b, emb), emb)

        u4 = self.up4(b)
        u4 = self.dec4(torch.cat([u4, h4], dim=1), emb)

        u3 = self.up3(u4)
        u3 = self.dec3(torch.cat([u3, h3], dim=1), emb)

        u2 = self.up2(u3)
        u2 = self.dec2(torch.cat([u2, h2], dim=1), emb)

        u1 = self.up1(u2)
        u1 = self.dec1(torch.cat([u1, h1], dim=1), emb)

        return self.out(u1)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps: int):
        super().__init__()
        betas = linear_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(1e-20))
        self.timesteps = int(timesteps)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sa = self.sqrt_alphas_cumprod[t][:, None, None, None]
        som = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sa * x0 + som * noise

    @torch.no_grad()
    def p_sample(
        self, model: nn.Module, xt: torch.Tensor, t: int, y: torch.Tensor
    ) -> torch.Tensor:
        b = xt.shape[0]
        ts = torch.full((b,), t, device=xt.device, dtype=torch.long)
        eps = model(xt, ts, y)

        beta_t = self.betas[t]
        alpha_t = 1.0 - beta_t
        mean = (1.0 / torch.sqrt(alpha_t)) * (
            xt - (beta_t / self.sqrt_one_minus_alphas_cumprod[t]) * eps
        )

        if t > 0:
            noise = torch.randn_like(xt)
            return mean + torch.sqrt(self.posterior_variance[t]) * noise
        return mean


def _infer_unet_params(sd: dict) -> tuple[int, int, int]:
    """num_classes, time_dim, base из state_dict ConditionalEpsilonUNet."""
    base = int(sd["in_conv.weight"].shape[0])
    time_dim = int(sd["time_mlp.0.weight"].shape[1])
    num_classes = int(sd["class_emb.weight"].shape[0])
    return num_classes, time_dim, base


class NotebookDiffusionSampler(nn.Module):
    """Тот же интерфейс генерации, что у DiffusionGAN.generate_image."""

    def __init__(self, unet: ConditionalEpsilonUNet, diffusion: GaussianDiffusion, image_size: int):
        super().__init__()
        self.unet = unet
        self.diffusion = diffusion
        self.image_size = image_size
        self.timesteps = diffusion.timesteps

    @torch.no_grad()
    def generate_image(self, class_id: int, device=None):
        dev = torch.device(device) if device is not None else next(self.unet.parameters()).device
        y = torch.tensor([class_id], device=dev, dtype=torch.long)
        x = torch.randn(1, 3, self.image_size, self.image_size, device=dev)
        for step in reversed(range(self.diffusion.timesteps)):
            x = self.diffusion.p_sample(self.unet, x, step, y)
        return x.clamp(-1.0, 1.0)


def load_notebook_checkpoint(path: str | Path, device: torch.device | None = None):
    """
    Возвращает (NotebookDiffusionSampler, class_names: list[str]).
    Предпочитает EMA-веса unet_ema.
    """
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(path, map_location=device)
    unet_sd = ckpt.get("unet_ema") or ckpt.get("unet")
    if not isinstance(unet_sd, dict):
        raise KeyError("В чекпоинте нет 'unet' / 'unet_ema'")

    num_classes, time_dim, base = _infer_unet_params(unet_sd)
    unet = ConditionalEpsilonUNet(time_dim=time_dim, num_classes=num_classes, base=base).to(device)
    unet.load_state_dict(unet_sd, strict=True)
    unet.eval()

    image_size = int(ckpt.get("image_size", 256))
    t_steps = int(ckpt.get("t_steps", 400))
    diffusion = GaussianDiffusion(t_steps).to(device)

    class_names = ckpt.get("class_names")
    if not isinstance(class_names, (list, tuple)) or len(class_names) != num_classes:
        class_names = [f"class_{i}" for i in range(num_classes)]

    sampler = NotebookDiffusionSampler(unet, diffusion, image_size).to(device)
    return sampler, list(class_names)
