"""The course notebook's U-Net for food segmentation: build, train, evaluate, predict (Set 11.1).

Architecture (``unet_tray_food_segmentation.ipynb``, 482,737 parameters):
three encoder blocks of two 3×3 conv + BatchNorm + ReLU (16, 32, 64
channels) with 2×2 max pooling between them, a 128-channel bottleneck, and
three decoder steps that upsample with a 2×2 transposed convolution,
concatenate the encoder features of the same size (the skip connections)
and convolve again; a 1×1 convolution gives one logit per pixel.

Training follows the notebook: input 128×208, pixels / 255, a random
horizontal flip of image and mask together, Adam (lr 1e-3), batch 16,
15 epochs, loss = binary cross-entropy + (1 − soft Dice), and the weights
of the epoch with the best validation Dice are kept. The metric is the hard
Dice of the 0/1 mask at threshold 0.5, per image.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .unet_data import (
    INPUT_SIZE,
    WEIGHTS_FILE,
    SegData,
    UNetPassport,
    load_passport,
    passport_path,
    save_passport,
)


Progress = Callable[[str, int, int], None]
Cancelled = Callable[[], bool]


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two 3×3 convolutions, each followed by BatchNorm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )  # fmt: skip


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 16) -> None:
        super().__init__()
        self.base = base
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1, self.enc2, self.enc3 = conv_block(in_ch, c1), conv_block(c1, c2), conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(c3, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), conv_block(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), conv_block(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_ch, 1)  # one score (logit) per pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_model(base: int = 16, seed: int | None = None) -> UNet:
    if seed is not None:
        torch.manual_seed(seed)
    return UNet(base=base)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Loss and metric
# --------------------------------------------------------------------------


def dice_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dice per image of (B, 1, H, W) tensors in [0, 1]: hard with 0/1 masks, soft with probabilities."""
    inter = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2 * inter + eps) / (total + eps)


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy + (1 − soft Dice), as in the notebook."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    soft_dice = dice_coef(torch.sigmoid(logits), target).mean()
    return bce + (1 - soft_dice)


def to_input(images: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float32 (N, 3, H, W) in [0, 1] on the same device."""
    return images.permute(0, 3, 1, 2).to(torch.float32) / 255.0


def _batches(count: int, size: int):
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


class TrainingCancelled(Exception):
    """Cancel was pressed before the first epoch finished."""


@dataclass(frozen=True)
class UNetTrainConfig:
    epochs: int = 15
    batch_size: int = 16
    learning_rate: float = 1e-3
    augment: bool = True  # random horizontal flip of image and mask
    seed: int = 42
    device: str = "cpu"

    def describe(self) -> dict:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "optimizer": "adam",
            "learning_rate": self.learning_rate,
            "loss": "BCE + (1 - soft Dice)",
            "augmentation": "random horizontal flip (p = 0.5)" if self.augment else "none",
            "seed": self.seed,
            "device": self.device,
        }


@dataclass(frozen=True)
class UNetTrainResult:
    history: dict[str, list[float]]  # train_loss, val_dice per finished epoch
    best_epoch: int  # 1-based; its weights are the model's
    best_val_dice: float
    epochs_done: int
    cancelled: bool
    seconds: float


def train(
    model: UNet,
    train_set: SegData,
    val_set: SegData,
    config: UNetTrainConfig,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
) -> UNetTrainResult:
    """Train in place and leave the weights of the best validation epoch in ``model``.

    Cancel stops after the current batch; the best finished epoch is kept
    (``TrainingCancelled``, weights as before, if none finished).
    """
    started = time.perf_counter()
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    model.to(device)
    initial = _snapshot(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    images = torch.from_numpy(train_set.images)
    masks = torch.from_numpy(train_set.masks)
    generator = torch.Generator().manual_seed(config.seed)
    history: dict[str, list[float]] = {"train_loss": [], "val_dice": []}
    best_dice, best_epoch, best_state = -1.0, 0, None
    batches = -(-len(train_set) // config.batch_size)

    def finish(stopped: bool) -> UNetTrainResult:
        if best_state is None:
            model.load_state_dict(initial)
            raise TrainingCancelled
        model.load_state_dict(best_state)
        return UNetTrainResult(history, best_epoch, best_dice, len(history["train_loss"]), stopped, time.perf_counter() - started)

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train_set), generator=generator)
        running = 0.0
        for step, batch in enumerate(_batches(len(train_set), config.batch_size)):
            if cancelled is not None and cancelled():
                return finish(True)
            index = order[batch]
            x = to_input(images[index]).to(device)
            y = masks[index].to(torch.float32).unsqueeze(1).to(device)
            if config.augment:
                flip = (torch.rand(len(index), generator=generator) < 0.5).to(device)
                x = torch.where(flip[:, None, None, None], x.flip(-1), x)
                y = torch.where(flip[:, None, None, None], y.flip(-1), y)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(index)
            if progress is not None:
                progress(f"Epoch {epoch}/{config.epochs}", step + 1, batches)
        dices = evaluate(model, val_set, config.batch_size, config.device, cancelled=cancelled)
        if dices is None:
            return finish(True)
        val_dice = float(dices.mean())
        history["train_loss"].append(running / len(train_set))
        history["val_dice"].append(val_dice)
        if val_dice > best_dice:
            best_dice, best_epoch, best_state = val_dice, epoch, _snapshot(model)
    return finish(False)


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


@torch.no_grad()
def predict_masks(
    model: UNet, images: np.ndarray, batch_size: int = 16, device: str = "cpu", threshold: float | None = None
) -> np.ndarray:
    """Food probability (N, H, W) float32 of uint8 images at the network size; 0/1 if ``threshold`` is given."""
    model.to(device).eval()
    out = np.empty(images.shape[:3], dtype=np.float32)
    for batch in _batches(len(images), batch_size):
        x = to_input(torch.from_numpy(images[batch]).to(device))
        out[batch] = torch.sigmoid(model(x))[:, 0].cpu().numpy()
    return out if threshold is None else (out > threshold).astype(np.uint8)


@torch.no_grad()
def evaluate(
    model: UNet,
    data: SegData,
    batch_size: int = 16,
    device: str = "cpu",
    threshold: float = 0.5,
    cancelled: Cancelled | None = None,
) -> np.ndarray | None:
    """Hard Dice of every image (N,) at ``threshold``; ``None`` if cancelled."""
    model.to(device).eval()
    dices = []
    for batch in _batches(len(data), batch_size):
        if cancelled is not None and cancelled():
            return None
        x = to_input(torch.from_numpy(data.images[batch]).to(device))
        y = torch.from_numpy(data.masks[batch]).to(torch.float32).unsqueeze(1).to(device)
        pred = (torch.sigmoid(model(x)) > threshold).float()
        dices.append(dice_coef(pred, y).cpu())
    return torch.cat(dices).numpy() if dices else np.empty(0, dtype=np.float32)


@torch.no_grad()
def food_probability(model: UNet, image: np.ndarray, input_size: tuple[int, int] = INPUT_SIZE, device: str = "cpu") -> np.ndarray:
    """Food probability (H0, W0) of one uint8 RGB image of any size.

    The image is resized to the network size, and the logits are upsampled
    bilinearly back to the image's own size before the sigmoid, so the mask
    has smooth edges at full resolution.
    """
    from PIL import Image

    height, width = input_size
    small = np.array(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)
    model.to(device).eval()
    logits = model(to_input(torch.from_numpy(small[None]).to(device)))
    logits = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
    return torch.sigmoid(logits)[0, 0].cpu().numpy()


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------


def passport_for(
    model: UNet,
    root: Path,
    train_set: SegData,
    val_set: SegData,
    test_set: SegData,
    split: str,
    held_out: tuple[str, ...],
    config: UNetTrainConfig,
    result: UNetTrainResult,
    test_dice: np.ndarray,
    test_iou: np.ndarray,
    threshold: float = 0.5,
) -> UNetPassport:
    import torchvision

    return UNetPassport(
        base=model.base,
        input_size=INPUT_SIZE,
        threshold=threshold,
        dataset={
            "name": "Tray Food Segmentation (TrayDataset)",
            "folder": str(root),
            "train_samples": len(train_set),
            "val_samples": len(val_set),
            "test_samples": len(test_set),
            "train_trays": len(train_set.trays),
            "split": split,
            "val_trays": list(held_out),
            "food_pixels_train": round(float(train_set.masks.mean()), 4),
        },
        training={
            **config.describe(),
            "parameters": count_parameters(model),
            "epochs_done": result.epochs_done,
            "cancelled": result.cancelled,
            "seconds": round(result.seconds, 1),
            "framework": f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}",
        },
        history={key: list(values) for key, values in result.history.items()},
        best_epoch=result.best_epoch,
        test={
            "dice_mean": float(test_dice.mean()) if len(test_dice) else None,
            "dice_std": float(test_dice.std()) if len(test_dice) else None,
            "iou_mean": float(test_iou.mean()) if len(test_iou) else None,
            "n": len(test_dice),
            "per_image": {name: round(float(d), 4) for name, d in zip(test_set.names, test_dice)},
        },
    )


def save_model(model: UNet, passport: UNetPassport, folder: Path) -> Path:
    """Write ``model.pt`` (the state_dict, on the CPU) and ``passport.json`` to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / WEIGHTS_FILE
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, weights)
    save_passport(passport, folder)
    return weights


def load_model(path: Path, device: str = "cpu") -> tuple[UNet, UNetPassport]:
    """The U-Net saved in a folder (or its ``model.pt``) with its passport; ``ValueError`` if unusable."""
    passport = load_passport(path)
    weights = passport_path(path).with_name(WEIGHTS_FILE)
    model = UNet(base=passport.base)
    try:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    except FileNotFoundError as error:
        raise ValueError(f"No {WEIGHTS_FILE} beside the passport in {weights.parent}.") from error
    except (RuntimeError, OSError, ValueError) as error:
        raise ValueError(f"{weights.name} does not hold weights for this U-Net ({error}).") from error
    return model.to(device).eval(), passport
