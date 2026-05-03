import torch
import torch.nn.functional as F
from torchvision.models import inception_v3
from scipy.linalg import sqrtm
import numpy as np


@torch.no_grad()
def compute_fid(fake, real, device="cpu", batch_size=32):
    """
    Считает FID маленькими батчами чтобы не кончалась память.
    """
    fake = (fake + 1) / 2
    real = (real + 1) / 2

    fake = F.interpolate(fake, size=(299, 299), mode="bilinear", align_corners=False)
    real = F.interpolate(real, size=(299, 299), mode="bilinear", align_corners=False)

    inception = inception_v3(weights="IMAGENET1K_V1", transform_input=False).to(device)
    inception.fc = torch.nn.Identity()
    inception.eval()

    def get_features(x):
        feats = []
        # Обрабатываем по batch_size чтобы не кончалась память
        for i in range(0, len(x), batch_size):
            batch = x[i:i+batch_size].to(device)
            feat  = inception(batch).cpu().numpy()
            feats.append(feat)
            del batch
            torch.cuda.empty_cache()
        return np.concatenate(feats, axis=0)

    act_fake = get_features(fake)
    act_real = get_features(real)

    # Удаляем inception из памяти
    del inception
    torch.cuda.empty_cache()

    mu_fake  = np.mean(act_fake, axis=0)
    mu_real  = np.mean(act_real, axis=0)
    sig_fake = np.cov(act_fake, rowvar=False)
    sig_real = np.cov(act_real, rowvar=False)

    covmean, _ = sqrtm(sig_fake @ sig_real, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = np.sum((mu_fake - mu_real) ** 2) + np.trace(
        sig_fake + sig_real - 2 * covmean
    )
    return float(fid)
