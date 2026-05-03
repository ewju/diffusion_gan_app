import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

class Discriminator(nn.Module):
    """
    Условный дискриминатор для 128px со Spectral Normalization.
    Добавлены дополнительные слои для большего разрешения.
    """
    def __init__(self, num_classes=6, img_size=128):
        super().__init__()
        
        # Для 128px добавляем больше слоёв: 128→64→32→16→8→4
        self.conv = nn.Sequential(
            # 128 → 64
            spectral_norm(nn.Conv2d(3, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            
            # 64 → 32
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            
            # 32 → 16
            spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            
            # 16 → 8 (ДОПОЛНИТЕЛЬНЫЙ СЛОЙ для 128px)
            spectral_norm(nn.Conv2d(256, 512, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            
            # 8 → 4 (ДОПОЛНИТЕЛЬНЫЙ СЛОЙ)
            spectral_norm(nn.Conv2d(512, 512, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
        )
        
        # Финальный слой: 4×4 → 1×1
        self.final = spectral_norm(nn.Conv2d(512, 1, 4, stride=2, padding=1))
        
        # Проекционный эмбеддинг класса (увеличиваем размер)
        self.class_embed = nn.Embedding(num_classes, 512)
        
        print(f"[INFO] Discriminator для {img_size}x{img_size} создан")
        print(f"[INFO] Слоёв: 5 downsampling (128→64→32→16→8→4)")

    def forward(self, x, y=None):
        features = self.conv(x)          # (B, 512, 4, 4)
        
        if y is not None:
            c = self.class_embed(y).unsqueeze(-1).unsqueeze(-1)  # (B, 512, 1, 1)
            features = features + c      # broadcast по spatial
        
        return self.final(features)      # (B, 1, 1, 1)