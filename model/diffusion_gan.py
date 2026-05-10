import os
import warnings
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import models, transforms
from torch.utils.data import DataLoader

from model.unet_diffusion import UNetDiffusion
from model.discriminator import Discriminator
from model.categories import CATEGORY_TO_ID
from model.metrics import compute_fid
from model.dataset_utils import get_dataloaders


# ---------------------------------------------------------
# БЕТА-РАСПИСАНИЕ
# ---------------------------------------------------------
def make_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02, device="cpu"):
    return torch.linspace(beta_start, beta_end, timesteps, device=device)


# ---------------------------------------------------------
# U-CCL
# ---------------------------------------------------------
def simulate_underwater(x, red_atten=0.8, green_atten=0.9, blue_atten=1.0, noise_std=0.02):
    atten = x.clone()
    atten[:, 0] *= red_atten
    atten[:, 1] *= green_atten
    atten[:, 2] *= blue_atten
    noise = torch.randn_like(atten) * noise_std
    return (atten + noise).clamp(-1, 1)


def inverse_underwater(x, red_gain=1.25, green_gain=1.1, blue_gain=1.0):
    inv = x.clone()
    inv[:, 0] *= red_gain
    inv[:, 1] *= green_gain
    inv[:, 2] *= blue_gain
    return inv.clamp(-1, 1)


# ---------------------------------------------------------
# PERCEPTUAL LOSS
# ---------------------------------------------------------
class VGGPerceptual(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.slice = nn.Sequential(*list(vgg.children())[:9]).to(device)
        for p in self.slice.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.slice(x)


# ---------------------------------------------------------
# DIFFUSION-GAN (ДЛЯ 128x128, НАЧИНАЕМ С НУЛЯ)
# ---------------------------------------------------------
class DiffusionGAN(nn.Module):
    def __init__(
        self,
        num_classes,
        timesteps=100,
        image_size=128,
        device=None,
        base_ch=128,
        time_dim=256,
    ):
        super().__init__()
        self.device    = device or "cuda" if torch.cuda.is_available() else "cpu"
        self.timesteps = timesteps
        self.image_size = image_size
        self.num_classes = num_classes

        self.unet = UNetDiffusion(
            num_classes=num_classes,
            base_ch=base_ch,
            time_dim=time_dim,
        ).to(self.device)
        
        self.discriminator = Discriminator(
            num_classes=num_classes, 
            img_size=image_size
        ).to(self.device)

        self.perceptual = VGGPerceptual(self.device)
        self.l1 = nn.L1Loss()

        betas = make_beta_schedule(timesteps, device=self.device)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))
        
        print(f"[INFO] DiffusionGAN инициализирован с нуля:")
        print(f"       timesteps={timesteps}, image_size={image_size}x{image_size}")

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return (
            self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1) * x0 +
            self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1) * noise
        )

    def p_sample(self, x, t, y):
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        alphas_t = self.alphas[t].view(-1, 1, 1, 1)

        eps = self.unet(x, t, y)
        mean = (1 / torch.sqrt(alphas_t)) * (x - betas_t / sqrt_om * eps)
        noise = torch.randn_like(x) if (t > 0).any() else torch.zeros_like(x)
        return mean + torch.sqrt(betas_t) * noise

    def gan_losses(self, real, fake, labels):
        pred_real = self.discriminator(real, labels)
        pred_fake = self.discriminator(fake, labels)
        
        # Hinge loss
        d_loss = F.relu(1.0 - pred_real).mean() + F.relu(1.0 + pred_fake).mean()
        g_loss = -pred_fake.mean()
        
        return d_loss, g_loss

    def perceptual_and_uccl_loss(self, real, fake):
        real_01 = (real + 1) / 2
        fake_01 = (fake + 1) / 2

        real_small = F.interpolate(real_01, size=(128, 128))
        fake_small = F.interpolate(fake_01, size=(128, 128))

        perc = self.l1(self.perceptual(real_small), self.perceptual(fake_small))

        fake_under = simulate_underwater(fake)
        fake_recon = inverse_underwater(fake_under)
        uccl = self.l1(fake_recon, fake)

        return perc, uccl

    @torch.no_grad()
    def generate_image(self, class_id, device=None):
        device = device or self.device
        y = torch.tensor([class_id], device=device)
        x = torch.randn(1, 3, self.image_size, self.image_size, device=device)

        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x, torch.tensor([t], device=device), y)

        return x.clamp(-1, 1)

    @torch.no_grad()
    def generate_batch(self, class_ids, device=None):
        device = device or self.device
        b = len(class_ids)
        y = torch.tensor(class_ids, device=device)
        x = torch.randn(b, 3, self.image_size, self.image_size, device=device)

        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch, y)

        return x.clamp(-1, 1)


# ---------------------------------------------------------
# ОБУЧЕНИЕ (НАЧИНАЕМ С НУЛЯ)
# ---------------------------------------------------------
def train_model(config):
    device = config["device"]
    data_root = config["data_root"]
    image_size = config["image_size"]
    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    train_loader, valid_loader = get_dataloaders(
        data_root=data_root,
        batch_size=config["batch_size"],
        image_size=image_size
    )

    epochs = config["epochs"]
    timesteps = config.get("timesteps", 100)
    lr = config.get("lr")
    lr_g = config.get("lr_g", (lr * 0.1) if lr is not None else 2e-5)
    lr_d = config.get("lr_d", lr if lr is not None else 2e-4)
    lambda_perc = config.get("lambda_perc", 0.5)
    lambda_uccl = config.get("lambda_uccl", 0.5)

    print(f"[INFO] Train={len(train_loader.dataset)}, Valid={len(valid_loader.dataset)}")
    print(f"[INFO] Эпохи={epochs}, Timesteps={timesteps}")
    print(f"[INFO] НАЧИНАЕМ ОБУЧЕНИЕ С НУЛЯ НА {image_size}x{image_size}")

    num_classes = len(CATEGORY_TO_ID)
    model = DiffusionGAN(
        num_classes=num_classes,
        timesteps=timesteps,
        image_size=image_size,
        device=device,
        base_ch=config.get("base_ch", 128),
        time_dim=config.get("time_dim", 256),
    ).to(device)

    opt_g = torch.optim.Adam(model.unet.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999), weight_decay=1e-4)

    scheduler_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=1e-6)
    scheduler_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=epochs, eta_min=1e-6)

    n_critic = config.get("n_critic", 2)

    use_amp = (device == "cuda")
    scaler_g = torch.amp.GradScaler('cuda', enabled=use_amp)
    scaler_d = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_fid = float('inf')
    history = {
        "loss": [],
        "fid": [],
        "iter_loss": [],
        "iter_d_loss": [],
    }
    callback = config.get("callback")
    step_callback = config.get("step_callback")
    stop_event = config.get("stop_event")
    steps_per_epoch = len(train_loader)
    total_steps = max(1, epochs * steps_per_epoch)
    init_cb = config.get("training_init_callback")
    if init_cb is not None:
        init_cb(
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
        )

    stopped = False
    global_step = 0

    for epoch in range(1, epochs + 1):
        fid_val = None
        model.train()
        running_d_loss = 0.0
        running_g_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        step = -1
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
            for _ in range(n_critic):
                opt_d.zero_grad()
                with torch.autocast(device_type=device, enabled=use_amp):
                    d_loss, _ = model.gan_losses(imgs, fake.detach(), labels)
                scaler_d.scale(d_loss).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), max_norm=1.0)
                scaler_d.step(opt_d)
                scaler_d.update()
                running_d_loss += d_loss.item()

            # Генератор
            opt_g.zero_grad()
            with torch.autocast(device_type=device, enabled=use_amp):
                diff_loss = F.mse_loss(eps_pred, noise)

                if step % 5 == 0:
                    perc_loss, uccl_loss = model.perceptual_and_uccl_loss(imgs, fake)
                else:
                    perc_loss = torch.tensor(0.0, device=device)
                    uccl_loss = torch.tensor(0.0, device=device)

                _, g_loss = model.gan_losses(imgs, fake, labels)
                loss_g = diff_loss + g_loss + lambda_perc * perc_loss + lambda_uccl * uccl_loss

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(model.unet.parameters(), max_norm=1.0)
            scaler_g.step(opt_g)
            scaler_g.update()
            
            running_g_loss += loss_g.item()
            pbar.set_postfix(d=f"{d_loss.item():.3f}", g=f"{loss_g.item():.3f}")

            global_step += 1
            history["iter_loss"].append(float(loss_g.item()))
            history["iter_d_loss"].append(float(d_loss.item()))
            if step_callback is not None:
                step_callback(
                    global_step,
                    total_steps,
                    float(loss_g.item()),
                    float(d_loss.item()),
                    epoch,
                    step,
                )

            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

        if step < 0:
            break

        batches_done = step + 1
        avg_d_loss = running_d_loss / (batches_done * n_critic)
        avg_g_loss = running_g_loss / batches_done

        print(f"[TRAIN] Epoch {epoch} | D: {avg_d_loss:.4f} | G: {avg_g_loss:.4f}")

        history["loss"].append(avg_g_loss)
        fid_epoch = None

        model.eval()

        # FID каждые 5 эпох
        if epoch % 5 == 0 and not stopped:
            all_real, all_fake = [], []
            val_batches = config.get("val_fid_batches", 5)
            
            with torch.no_grad():
                for batch_idx, (imgs, labels) in enumerate(valid_loader):
                    if batch_idx >= val_batches:
                        break
                    imgs = imgs.to(device)
                    labels = labels.to(device)
                    fake_batch = model.generate_batch(labels.tolist(), device=device)
                    all_real.append(imgs.cpu())
                    all_fake.append(fake_batch.cpu())

            real_all = torch.cat(all_real)
            fake_all = torch.cat(all_fake)
            fid_val = compute_fid(fake_all, real_all, device=device)
            fid_epoch = fid_val
            print(f"[VAL] FID: {fid_val:.4f}")

            if fid_val < best_fid:
                best_fid = fid_val
                torch.save({
                    "epoch": epoch,
                    "unet": model.unet.state_dict(),
                    "discriminator": model.discriminator.state_dict(),
                    "fid": fid_val,
                }, f"{save_dir}/checkpoint_best.pt")
                print(f"🎉 НОВЫЙ ЛУЧШИЙ FID={fid_val:.2f} 🎉")

        history["fid"].append(
            float(fid_epoch) if fid_epoch is not None else float("nan")
        )
        if callback is not None:
            callback(epoch, epochs, avg_g_loss, fid_epoch)

        epoch_end_cb = config.get("epoch_end_callback")
        if epoch_end_cb is not None:
            epoch_end_cb(
                {
                    "loss": list(history["loss"]),
                    "fid": list(history["fid"]),
                    "iter_loss": history["iter_loss"],
                    "iter_d_loss": history["iter_d_loss"],
                }
            )

        scheduler_g.step()
        scheduler_d.step()

        if not stopped:
            # Сохраняем примеры
            with torch.no_grad():
                for class_id, class_name in enumerate(CATEGORY_TO_ID.keys()):
                    sample = model.generate_image(class_id, device=device)
                    sample_img = (sample.squeeze().clamp(-1, 1) * 0.5 + 0.5)
                    transforms.ToPILImage()(sample_img.cpu()).save(
                        f"{save_dir}/sample_epoch{epoch:03d}_{class_name}.png"
                    )
            print(f"✓ Примеры сохранены")

        if not stopped and epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "unet": model.unet.state_dict(),
                "discriminator": model.discriminator.state_dict(),
                "fid": fid_val if fid_val is not None else -1,
            }, f"{save_dir}/checkpoint_epoch{epoch:03d}.pt")
            print(f"✓ Сохранён checkpoint_epoch{epoch:03d}.pt")

        if stopped:
            print("[INFO] Обучение остановлено пользователем.")
            break

    return {
        "status": "stopped" if stopped else "done",
        "epochs": epochs,
        "best_fid": best_fid,
        "loss": history["loss"],
        "fid": history["fid"],
        "iter_loss": history["iter_loss"],
        "iter_d_loss": history["iter_d_loss"],
        "stopped": stopped,
    }

# ---------------------------------------------------------
# ЗАГРУЗКА ОБУЧЕННОЙ МОДЕЛИ ДЛЯ GUI
# ---------------------------------------------------------
def _infer_unet_hparams_from_state_dict(unet_sd):
    """Совместимость с чекпоинтами: base_ch из in_conv; time_dim из Linear в первом DownBlock."""
    base_ch, time_dim = 128, 256
    if not isinstance(unet_sd, dict):
        return base_ch, time_dim
    w = unet_sd.get("in_conv.weight")
    if w is not None:
        base_ch = int(w.shape[0])
    tw = unet_sd.get("down1.res.time_mlp.weight")
    if tw is not None:
        time_dim = int(tw.shape[1])
    return base_ch, time_dim


def load_trained_model(path, device=None, image_size=128, timesteps=50):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(CATEGORY_TO_ID)

    ckpt = torch.load(path, map_location=device)
    unet_sd = ckpt["unet"] if isinstance(ckpt, dict) and "unet" in ckpt else None
    base_ch, time_dim = _infer_unet_hparams_from_state_dict(unet_sd)

    model = DiffusionGAN(
        num_classes=num_classes,
        timesteps=timesteps,
        image_size=image_size,
        device=device,
        base_ch=base_ch,
        time_dim=time_dim,
    ).to(device)

    if unet_sd is not None:
        model.unet.load_state_dict(unet_sd, strict=True)
    if isinstance(ckpt, dict) and "discriminator" in ckpt:
        try:
            model.discriminator.load_state_dict(ckpt["discriminator"], strict=True)
        except RuntimeError as e:
            warnings.warn(
                "Веса дискриминатора не совпали с текущей архитектурой; "
                "для вкладки «Генерация» используется только UNet. "
                f"Причина: {e}",
                stacklevel=2,
            )

    model.eval()
    return model

if __name__ == "__main__":
    _root = Path(__file__).resolve().parent.parent
    config = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "data_root": str(_root / "data"),
        "batch_size": 16,
        "epochs": 50,
        "image_size": 128,
        "timesteps": 100,
        "lr_g": 2e-5,
        "lr_d": 2e-4,
        "save_dir": str(_root / "checkpoints"),
        "lambda_perc": 0.5,
        "lambda_uccl": 0.5,
        "val_fid_batches": 4,
        "n_critic": 3,
    }

    print("=== Запуск обучения Diffusion-GAN на 128x128 С НУЛЯ ===")
    result = train_model(config)
    print(f"=== Готово: {result} ===")