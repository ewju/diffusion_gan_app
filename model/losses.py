import torch
import torch.nn as nn
import torch.nn.functional as F


def gan_loss(discriminator, real_images, fake_images):
    """
    Простой GAN-loss (BCE) для Diffusion-GAN.
    Можно заменить на hinge/WGAN при желании.
    """
    real_logits = discriminator(real_images)
    fake_logits = discriminator(fake_images.detach())

    real_labels = torch.ones_like(real_logits)
    fake_labels = torch.zeros_like(fake_logits)

    loss_real = F.binary_cross_entropy_with_logits(real_logits, real_labels)
    loss_fake = F.binary_cross_entropy_with_logits(fake_logits, fake_labels)

    return (loss_real + loss_fake) * 0.5
