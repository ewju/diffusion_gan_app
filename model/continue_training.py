import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model.unet_diffusion import UNetDiffusion
from model.discriminator import Discriminator
from model.diffusion_gan import DiffusionGAN
from model.categories import CATEGORY_TO_ID
from model.metrics import compute_fid
from model.dataset_utils import get_dataloaders

# ---------------------------------------------------------
# КОНФИГ - ПРОДОЛЖЕНИЕ С ЛУЧШЕГО ЧЕКПОИНТА
# ---------------------------------------------------------
CHECKPOINT = _ROOT / "checkpoints" / "checkpoint_best.pt"
DATA_ROOT = _ROOT / "data"
SAVE_DIR = _ROOT / "checkpoints"

if not CHECKPOINT.is_file():
    print(f"[ERROR] Чекпоинт не найден: {CHECKPOINT}")
    sys.exit(1)

config = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": 64,  # Оставляем 64x64
    "timesteps": 50,
    "batch_size": 64,
    "epochs": 20,  # Ещё 20 эпох для доработки
    "lr_g": 5e-6,  # ОЧЕНЬ маленький шаг (было 5e-5)
    "lr_d": 5e-6,  # ОЧЕНЬ маленький шаг
    "lambda_perc": 0.3,
    "lambda_uccl": 0.3,
    "val_fid_batches": 5,
    "fid_every": 5,
    "n_critic": 1,
}

device = config["device"]
use_amp = (device == "cuda")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

print(f"[INFO] Device: {device}")
print(f"[INFO] ПРОДОЛЖЕНИЕ ОБУЧЕНИЯ С FID=240")
print(f"[INFO] LR уменьшен до {config['lr_g']:.0e} для аккуратной доработки")

# ---------------------------------------------------------
# ДАТАСЕТ
# ---------------------------------------------------------
train_loader, valid_loader = get_dataloaders(
    data_root=str(DATA_ROOT),
    batch_size=config["batch_size"],
    image_size=config["image_size"],
)
print(f"[INFO] Train={len(train_loader.dataset)}, Valid={len(valid_loader.dataset)}")

# ---------------------------------------------------------
# МОДЕЛЬ
# ---------------------------------------------------------
num_classes = len(CATEGORY_TO_ID)
model = DiffusionGAN(
    num_classes=num_classes,
    timesteps=config["timesteps"],
    image_size=config["image_size"],
    device=device,
).to(device)

# ---------------------------------------------------------
# ЗАГРУЗКА ЛУЧШЕГО ЧЕКПОИНТА
# ---------------------------------------------------------
print(f"\n[INFO] Загружаем чекпоинт...")
checkpoint = torch.load(CHECKPOINT, map_location=device)

try:
    model.unet.load_state_dict(checkpoint["unet"])
    print(f"[INFO] UNet загружен ✓")
except Exception as e:
    print(f"[ERROR] Не удалось загрузить UNet: {e}")
    print(f"[INFO] Пробуем загрузить только UNet без strict...")
    model.unet.load_state_dict(checkpoint["unet"], strict=False)
    print(f"[INFO] UNet загружен (non-strict) ✓")

if "discriminator" in checkpoint:
    try:
        model.discriminator.load_state_dict(checkpoint["discriminator"])
        print(f"[INFO] Дискриминатор загружен ✓")
    except Exception:
        print(f"[INFO] Дискриминатор будет с нуля")

start_epoch = checkpoint.get("epoch", 60)
best_fid = checkpoint.get("fid", 240.36)
print(f"[INFO] Загружена эпоха {start_epoch}, лучший FID={best_fid:.2f}")

# ---------------------------------------------------------
# ОПТИМИЗАТОРЫ (ОЧЕНЬ МАЛЕНЬКИЙ LR)
# ---------------------------------------------------------
opt_g = torch.optim.Adam(model.unet.parameters(), lr=config["lr_g"], betas=(0.5, 0.999))
opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=config["lr_d"], betas=(0.5, 0.999))

scheduler_g = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_g, mode='min', factor=0.8, patience=3)
scheduler_d = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_d, mode='min', factor=0.8, patience=3)

scaler_g = torch.amp.GradScaler('cuda', enabled=use_amp)
scaler_d = torch.amp.GradScaler('cuda', enabled=use_amp)

# ---------------------------------------------------------
# ПРОДОЛЖЕНИЕ ОБУЧЕНИЯ
# ---------------------------------------------------------
print("\n" + "="*50)
print(f"АККУРАТНАЯ ДОРАБОТКА С ЭПОХИ {start_epoch}")
print("="*50)

for epoch in range(1, config["epochs"] + 1):
    global_epoch = start_epoch + epoch
    model.train()
    running_loss = 0.0
    running_d_loss = 0.0
    running_g_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {global_epoch}")
    for step, (imgs, labels) in enumerate(pbar):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device, enabled=use_amp):
            noise = torch.randn_like(imgs)
            t = torch.randint(0, model.timesteps, (imgs.size(0),), device=device)
            xt = model.q_sample(imgs, t, noise)
            eps_pred = model.unet(xt, t, labels)
            sqrt_acp = model.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
            sqrt_om = model.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
            fake = (xt - sqrt_om * eps_pred) / sqrt_acp
            fake = fake.clamp(-1, 1)

        # Дискриминатор
        opt_d.zero_grad()
        with torch.autocast(device_type=device, enabled=use_amp):
            pred_real = model.discriminator(imgs, labels)
            pred_fake = model.discriminator(fake.detach(), labels)
            d_loss = (F.softplus(-pred_real).mean() + F.softplus(pred_fake).mean())
        
        scaler_d.scale(d_loss).backward()
        scaler_d.step(opt_d)
        scaler_d.update()

        # Генератор
        opt_g.zero_grad()
        with torch.autocast(device_type=device, enabled=use_amp):
            diff_loss = F.mse_loss(eps_pred, noise)
            
            if step % 5 == 0:
                perc_loss, uccl_loss = model.perceptual_and_uccl_loss(imgs, fake)
            else:
                perc_loss = torch.tensor(0.0, device=device)
                uccl_loss = torch.tensor(0.0, device=device)
            
            pred_fake_g = model.discriminator(fake, labels)
            g_loss = F.softplus(-pred_fake_g).mean()
            loss_g = (diff_loss + g_loss + 
                     config["lambda_perc"] * perc_loss + 
                     config["lambda_uccl"] * uccl_loss)

        scaler_g.scale(loss_g).backward()
        scaler_g.step(opt_g)
        scaler_g.update()

        running_loss += (d_loss.item() + loss_g.item())
        running_d_loss += d_loss.item()
        running_g_loss += loss_g.item()
        pbar.set_postfix(d=f"{d_loss.item():.3f}", g=f"{loss_g.item():.3f}")

    avg_d_loss = running_d_loss / len(train_loader)
    avg_g_loss = running_g_loss / len(train_loader)
    
    print(f"[TRAIN] Epoch {global_epoch} | D: {avg_d_loss:.4f} | G: {avg_g_loss:.4f}")

    # FID каждые 5 эпох
    if epoch % config["fid_every"] == 0:
        all_real, all_fake = [], []
        print("[VAL] Считаем FID...")
        with torch.no_grad():
            for batch_idx, (imgs, labels) in enumerate(valid_loader):
                if batch_idx >= config["val_fid_batches"]:
                    break
                imgs = imgs.to(device)
                labels = labels.to(device)
                fake_batch = model.generate_batch(labels.tolist(), device=device)
                all_real.append(imgs.cpu())
                all_fake.append(fake_batch.cpu())
        
        fid_val = compute_fid(torch.cat(all_fake), torch.cat(all_real), device=device)
        print(f"[VAL] FID: {fid_val:.2f}")
        
        if fid_val < best_fid:
            best_fid = fid_val
            torch.save({
                "epoch": global_epoch,
                "unet": model.unet.state_dict(),
                "discriminator": model.discriminator.state_dict(),
                "fid": fid_val,
            }, str(SAVE_DIR / "checkpoint_best.pt"))
            print(f"🎉 НОВЫЙ ЛУЧШИЙ FID={fid_val:.2f} 🎉")
    
    scheduler_g.step(avg_g_loss)
    scheduler_d.step(avg_d_loss)

    # Генерация примеров
    with torch.no_grad():
        print("[GEN] Генерация примеров...")
        for class_id, class_name in enumerate(CATEGORY_TO_ID.keys()):
            sample = model.generate_image(class_id, device=device)
            sample_img = (sample.squeeze().clamp(-1, 1) * 0.5 + 0.5)
            sample_std = sample.std().item()
            
            if class_id == 0:
                print(f"[DIAG] {class_name}: std={sample_std:.3f}")
            
            transforms.ToPILImage()(sample_img.cpu()).save(
                str(SAVE_DIR / f"sample_epoch{global_epoch:03d}_{class_name}.png")
            )
    print("✓ Примеры сохранены")

print(f"\n{'='*50}")
print(f"✅ ДОРАБОТКА ЗАВЕРШЕНА!")
print(f"Лучший FID: {best_fid:.2f}")
print(f"{'='*50}")