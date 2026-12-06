"""Tree-Ring "Crack in the Bark" attack — Lin & Juarez, USENIX Security 2025 [11].

Algorithm 1: a surrogate ResNet18 detector is trained on the FFT of VAE-recovered
latents (encode only, no DDIM inversion), then PGD in the VAE latent space pushes
each watermarked image toward the "non-watermarked" class under an L-infinity
budget; the perturbed latent is decoded back to an image. Adversarial examples
transfer to the real Tree-Ring detector.

This module is built on the project's adapted Tree-Ring codebase — same
InversableStableDiffusionPipeline, same optim_utils, same VAE, same transform_img
and generation API as test_tree_ring_large_eval.py. It intentionally mirrors the
project's existing vae_attack (a plain encode/decode roundtrip, which [11] shows
is the weaker "regenerative" attack) so the two can be compared directly.

Official attack code: doi.org/10.5281/zenodo.15595719 (CC BY-NC-SA 4.0).
Where this reference implementation makes a choice [11] does not pin down
(fft_shift, FFT feature composition, budget units), it follows the project's own
detector convention (fftshift) and marks the choice in a comment. Validate
against the official code before final scientific reporting.

Контекст: H2 (Tree-Ring), раздел 3 videnie.docx. В configs/experiment.yaml
SynthID выключен (spring stage), поэтому здесь только Tree-Ring.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from optim_utils import (
    set_random_seed,
    get_watermarking_mask,
    get_watermarking_pattern,
    inject_watermark,
    transform_img,
)


# ─────────────────────────────────────────────────────────────────────────────
# Defaults — mirror configs/baseline.yaml + test_tree_ring_large_eval.py
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 512
STEPS = 10
GUIDANCE_SCALE = 7.5

ARGS = type("Args", (), {
    "w_seed": 999999, "w_pattern": "rand", "w_mask_shape": "circle",
    "w_radius": 10, "w_channel": 0, "w_injection": "complex",
    "w_measurement": "l1_complex",
})()

# PGD hyperparameters from [11], Algorithm 1 / Section on attack deployment.
PGD_STEPS = 200
PGD_ALPHA = 0.05
PGD_TARGET_LABEL = 1          # surrogate class "non-watermarked" (0 = Wm, 1 = UnWm)

# Surrogate training (Section on surrogate detector).
SURROGATE_EPOCHS = 100        # save best-by-val every 100 epochs
SURROGATE_BATCH = 32
SURROGATE_LR = 1e-3
SURROGATE_VAL_SPLIT = 0.3     # 7:3 train/val
SURROGATE_CKPT = Path("ckpts/crack_in_bark_surrogate_resnet18.pt")


# ─────────────────────────────────────────────────────────────────────────────
# VAE encode / decode — identical path to project's vae_attack
# ─────────────────────────────────────────────────────────────────────────────
def vae_encode(pipe, image: Image.Image, device: str) -> torch.Tensor:
    """PIL image -> VAE latent z = E(x) * scaling_factor, returned in fp32 [1,C,h,w]."""
    tensor = transform_img(image, target_size=IMAGE_SIZE).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=pipe.vae.dtype)
    with torch.inference_mode():
        encoded = pipe.vae.encode(tensor).latent_dist.mode()
        encoded = encoded * pipe.vae.config.scaling_factor
    return encoded.float()


def vae_decode_to_pil(pipe, z: torch.Tensor) -> Image.Image:
    """Latent z [1,C,h,w] -> PIL image (matches project's vae_attack conversion)."""
    with torch.inference_mode():
        decoded = pipe.vae.decode(
            (z / pipe.vae.config.scaling_factor).to(pipe.vae.dtype)
        ).sample
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    array = decoded[0].permute(1, 2, 0).float().cpu().numpy() * 255
    array = array.round().astype(np.uint8)
    return Image.fromarray(array)


def fft_feature(z: torch.Tensor) -> torch.Tensor:
    """FFT feature of a VAE latent. Matches the project detector's fftshift convention.

    [11] feeds the Fourier representation of the latent to the surrogate; the exact
    composition (real / real+imag) is not pinned in the abstract. We use the real
    component of fftshift(fft2(z)), consistent with score_one_image in
    test_tree_ring_large_eval.py. Validate against official code before reporting.
    """
    Z = torch.fft.fftshift(torch.fft.fft2(z), dim=(-1, -2))
    return Z.real


# ─────────────────────────────────────────────────────────────────────────────
# Surrogate dataset (precomputed FFT features of VAE latents)
# ─────────────────────────────────────────────────────────────────────────────
class LatentFFTDataset(torch.utils.data.Dataset):
    """Each item: (fft_feature(z), label) with label 0 = Wm, 1 = UnWm."""

    def __init__(self, pipe, wm_images: List[Image.Image],
                 unwm_images: List[Image.Image], device: str):
        self.items: List[Tuple[torch.Tensor, int]] = []
        for img in wm_images:
            self.items.append((fft_feature(vae_encode(pipe, img, device)).squeeze(0).cpu(), 0))
        for img in unwm_images:
            self.items.append((fft_feature(vae_encode(pipe, img, device)).squeeze(0).cpu(), 1))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i][0], self.items[i][1]


def build_surrogate(num_channels: int) -> nn.Module:
    """ResNet18 binary classifier with conv1 adapted to the FFT feature channels."""
    net = models.resnet18(weights=None, num_classes=2)
    net.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return net


def train_surrogate(pipe, wm_images: List[Image.Image], unwm_images: List[Image.Image],
                    device: str, epochs: int = SURROGATE_EPOCHS,
                    ckpt_path: Path = SURROGATE_CKPT) -> nn.Module:
    """Train the surrogate detector (Algorithm 1, surrogate stage)."""
    from torch.utils.data import DataLoader

    ds = LatentFFTDataset(pipe, wm_images, unwm_images, device)
    n_val = int(len(ds) * SURROGATE_VAL_SPLIT)
    n_tr = len(ds) - n_val
    tr, va = torch.utils.data.random_split(
        ds, [n_tr, n_val], generator=torch.Generator().manual_seed(0)
    )
    tl = DataLoader(tr, batch_size=SURROGATE_BATCH, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=SURROGATE_BATCH, shuffle=False, num_workers=0)

    num_channels = ds[0][0].shape[0]
    net = build_surrogate(num_channels).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=SURROGATE_LR)
    crit = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    for ep in range(1, epochs + 1):
        net.train()
        for feats, labels in tl:
            feats, labels = feats.to(device), labels.to(device)
            opt.zero_grad()
            loss = crit(net(feats), labels)
            loss.backward()
            opt.step()
        if ep % 100 == 0 or ep == epochs:
            net.eval()
            correct = total = 0
            with torch.no_grad():
                for feats, labels in vl:
                    feats, labels = feats.to(device), labels.to(device)
                    correct += (net(feats).argmax(1) == labels).sum().item()
                    total += labels.numel()
            acc = correct / max(total, 1)
            print(f"[surrogate] epoch {ep}: val_acc={acc:.4f}")
            if acc > best_acc:
                best_acc, best_state = acc, {k: v.cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ckpt_path)
    print(f"[surrogate] best_val_acc={best_acc:.4f} saved -> {ckpt_path}")
    return net.eval()


def load_surrogate(device: str, ckpt_path: Path = SURROGATE_CKPT,
                   num_channels: int = 4) -> nn.Module:
    net = build_surrogate(num_channels).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location=device))
    return net.eval()


# ─────────────────────────────────────────────────────────────────────────────
# Surrogate training-set generation — mirrors the project's matched-pair loop
# ─────────────────────────────────────────────────────────────────────────────
def generate_surrogate_training_set(
    pipe, args=ARGS, n_pairs: int = 1500, prompts: List[str] = None,
    base_seed: int = 40000, device: str = "cuda",
) -> Tuple[List[Image.Image], List[Image.Image]]:
    """Generate n_pairs matched (UnWm, Wm) pairs for surrogate training.

    This is the "Wm & UnWm" ideal training set from [11]. The "Wm & Pub" realistic
    set (watermarked SD images vs public real images such as ImageNet) requires an
    external dataset and is not generated here; see README.
    """
    if prompts is None:
        prompts = ["A realistic photograph of a natural scene"]  # minimal; pass the 20-prompt bank for variety
    wm_images, unwm_images = [], []
    for i in range(n_pairs):
        seed = base_seed + i
        prompt = prompts[i % len(prompts)]
        set_random_seed(seed)
        initial_latents = pipe.get_random_latents(height=IMAGE_SIZE, width=IMAGE_SIZE)
        mask = get_watermarking_mask(initial_latents, args, device)
        target_patch = get_watermarking_pattern(
            pipe, args, device, shape=tuple(initial_latents.shape)
        )
        marked = inject_watermark(
            initial_latents.float().clone(), mask, target_patch, args
        ).to(dtype=initial_latents.dtype)
        with torch.inference_mode():
            unwm_images.append(
                pipe(prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                     num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                     latents=initial_latents.clone()).images[0]
            )
            wm_images.append(
                pipe(prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                     num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                     latents=marked).images[0]
            )
        if (i + 1) % 100 == 0:
            print(f"[surrogate-gen] {i + 1}/{n_pairs} pairs")
    return wm_images, unwm_images


# ─────────────────────────────────────────────────────────────────────────────
# Budget and PGD attack (Algorithm 1, deploy stage)
# ─────────────────────────────────────────────────────────────────────────────
def compute_budget(pipe, wm_images: List[Image.Image], device: str,
                   sample: int = 200) -> float:
    """delta = 1 / p, where p = max|z| over watermarked latents (rule of [11]).

    UNITS CAVEAT: [11]'s ablation (Fig. 7) scans delta in {8, 16, 32}; the 1/p rule
    yields a different magnitude. The exact scaling is in the official code; treat
    delta as a tunable and cross-check. Returns the 1/p value by default.
    """
    mx = 0.0
    for img in wm_images[:sample]:
        z = vae_encode(pipe, img, device)
        mx = max(mx, float(z.abs().max()))
    p = mx if mx > 0 else 1.0
    delta = 1.0 / p
    print(f"[attack] budget delta=1/p, p={p:.4f} -> delta={delta:.6f} "
          f"(ablation scan: {{8, 16, 32}})")
    return delta


def crack_in_bark_attack(
    image: Image.Image, pipe, surrogate: nn.Module, delta: float,
    steps: int = PGD_STEPS, alpha: float = PGD_ALPHA,
    target_label: int = PGD_TARGET_LABEL, device: str = "cuda",
) -> Image.Image:
    """Algorithm 1 (deploy). Same signature shape as the project's vae_attack(image, pipe).

    encode (no grad) -> PGD on the VAE latent via the surrogate -> decode.
    The VAE encoder is outside the gradient loop (only the surrogate is
    differentiated), which also avoids fp16 encoder gradient instability.
    """
    pipe.vae.eval()
    surrogate.eval()

    z_orig = vae_encode(pipe, image, device)                 # [1,C,h,w] fp32, no grad
    z_adv = z_orig.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z_adv], lr=alpha)                # [11]: "z <- z - Adam(z, g)"
    target = torch.full((z_adv.shape[0],), target_label, device=device, dtype=torch.long)

    for _ in range(steps):
        feat = fft_feature(z_adv)
        logits = surrogate(feat)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            z_adv.clamp_(min=z_orig - delta, max=z_orig + delta)   # L-inf budget around z_orig
        z_adv.requires_grad_(True)

    return vae_decode_to_pil(pipe, z_adv.detach())
