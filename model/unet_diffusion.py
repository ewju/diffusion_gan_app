import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def sinusoidal_embedding(timesteps, dim):
    device = timesteps.device
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
    emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, num_classes=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.class_mlp = nn.Linear(num_classes, out_ch) if num_classes is not None else None

        # ВАЖНО: НЕ inplace
        self.act = nn.SiLU(inplace=False)

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb, c_emb=None):
        h = self.conv1(x)
        h = self.act(h)

        # clone() предотвращает inplace‑конфликты
        t = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1).clone()
        h = h + t

        if self.class_mlp is not None and c_emb is not None:
            c = self.class_mlp(c_emb).unsqueeze(-1).unsqueeze(-1).clone()
            h = h + c

        h = self.conv2(h)
        h = self.act(h)

        return h + self.skip(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, num_classes=None):
        super().__init__()
        self.res = ResidualBlock(in_ch, out_ch, time_dim, num_classes)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x, t_emb, c_emb=None):
        x = self.res(x, t_emb, c_emb)
        skip = x.clone()
        x = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_dim, num_classes=None):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.res = ResidualBlock(out_ch + skip_ch, out_ch, time_dim, num_classes)

    def forward(self, x, skip, t_emb, c_emb=None):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1).clone()
        x = self.res(x, t_emb, c_emb)
        return x


class UNetDiffusion(nn.Module):
    def __init__(self, num_classes, base_ch=48, time_dim=128):
        super().__init__()
        self.time_dim = time_dim
        self.num_classes = num_classes

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(inplace=False),
            nn.Linear(time_dim, time_dim),
        )

        self.class_embed = nn.Embedding(num_classes, num_classes)

        self.in_conv = nn.Conv2d(3, base_ch, 3, padding=1)

        self.down1 = DownBlock(base_ch, base_ch * 2, time_dim, num_classes)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4, time_dim, num_classes)
        self.down3 = DownBlock(base_ch * 4, base_ch * 4, time_dim, num_classes)

        self.mid = ResidualBlock(base_ch * 4, base_ch * 4, time_dim, num_classes)

        self.up3 = UpBlock(base_ch * 4, base_ch * 4, base_ch * 4, time_dim, num_classes)
        self.up2 = UpBlock(base_ch * 4, base_ch * 4, base_ch * 2, time_dim, num_classes)
        self.up1 = UpBlock(base_ch * 2, base_ch * 2, base_ch, time_dim, num_classes)

        self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)

    def forward(self, x, t, y):
        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)

        c_emb = self.class_embed(y)

        x = self.in_conv(x)

        x, s1 = self.down1(x, t_emb, c_emb)
        x, s2 = self.down2(x, t_emb, c_emb)
        x, s3 = self.down3(x, t_emb, c_emb)

        x = self.mid(x, t_emb, c_emb)

        x = self.up3(x, s3, t_emb, c_emb)
        x = self.up2(x, s2, t_emb, c_emb)
        x = self.up1(x, s1, t_emb, c_emb)

        x = self.out_conv(x)
        return x  