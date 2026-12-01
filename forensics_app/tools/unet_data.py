"""Tray food data, masks, splits and the U-Net passport (Set 11.1).

Nothing here needs PyTorch; the network and its training live in ``unet.py``.

Dataset. *Tray Food Segmentation* (``TrayDataset.zip`` from the Lab 10
materials, unzipped to ``data/tray/TrayDataset``) has four folders:
``XTrain``/``yTrain`` (1,241 images and masks) and ``XTest``/``yTest`` (8).
An image and its mask share a file name (``1001a01.jpg`` ↔ ``1001a01.png``).
Every mask pixel holds a class index: 0 background, 1 tray, 2 cutlery,
3 form, 4 straw, 5…42 food and drink (``classes.csv``). Masks are saved as
RGB with three identical channels.

Task. As in the course notebook, the 43 classes are merged into a binary
problem: **food** (class 5 and above) against **not food** (0–4). Masks are
resized with NEAREST, never bilinearly, so no new class values appear, and
mapped to 0/1 afterwards.

Trays. The 1,241 training images are 17 trays, each photographed 73 times in
other positions (``1001a01`` … ``1001a73`` is tray ``1001a``). A random split
(the notebook's 15%) puts photos of the same tray on both sides, so its
validation score measures recognising known trays. :func:`split_by_tray`
holds out whole trays instead. The 8 test images are 8 further trays.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
TRAY_DIR = ROOT / "data" / "tray" / "TrayDataset"
MODELS_DIR = ROOT / "data" / "tray" / "models"
DEFAULT_MODEL_DIR = MODELS_DIR / "unet_food"
WEIGHTS_FILE = "model.pt"
PASSPORT_FILE = "passport.json"
PASSPORT_FORMAT = "forensics-unet-passport/1"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
INPUT_SIZE = (128, 208)  # (height, width): the trays' 256×416 halved; divisible by 8 for 3 poolings
FIRST_FOOD = 5  # class index of 'meatball', the first food class
SEGMENT_CLASSES = ("not food", "food")

# classes.csv of the dataset, used when the file is missing
CLASS_NAMES = (
    "background", "tray", "cutlery", "form", "straw", "meatball", "beef", "roast lamb",
    "beef tomato casserole", "ham", "bean", "cucumber", "leaf", "tomato", "boiled rice",
    "beef mexican meatballs", "spinach and pumpkin risotto", "baked fish", "gravy", "zucchini",
    "carrot", "broccoli", "pumpkin", "celery", "sandwich", "side salad", "tartare sauce",
    "jacket potato", "creamed potato", "bread", "margarine", "soup", "apple", "canned fruit",
    "milk", "vanilla yogurt", "jelly", "custard", "lemon sponge", "juice", "apple juice",
    "orange juice", "water",
)  # fmt: skip

Progress = Callable[[str, int, int], None]
Cancelled = Callable[[], bool]


class LoadingCancelled(Exception):
    """Cancel was pressed while the images were being read."""


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."))


def find_split(root: Path, name: str) -> Path:
    """The folder called ``name`` (``XTrain``, ``yTest``…) in ``root`` or below it."""
    direct = root / name
    if direct.is_dir():
        return direct
    for path in sorted(root.rglob(name)):
        if path.is_dir() and "__MACOSX" not in path.parts:
            return path
    raise ValueError(f"No {name} folder inside {root}.")


def pair_files(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Each image with the mask of the same file name (any extension, any case)."""
    masks = {p.stem: p for p in list_images(mask_dir)}
    pairs = [(p, masks[p.stem]) for p in list_images(image_dir) if p.stem in masks]
    if not pairs:
        raise ValueError(f"No image in {image_dir.name} has a mask of the same name in {mask_dir.name}.")
    return pairs


def dataset_pairs(root: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """(training pairs, test pairs) of a TrayDataset folder."""
    train = pair_files(find_split(root, "XTrain"), find_split(root, "yTrain"))
    test = pair_files(find_split(root, "XTest"), find_split(root, "yTest"))
    return train, test


def read_class_names(root: Path) -> tuple[str, ...]:
    """Class names by index from the dataset's ``classes.csv`` (the built-in list without it)."""
    path = root / "classes.csv"
    if not path.is_file():
        return CLASS_NAMES
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted((int(row["_id"]), row["_name"]) for row in csv.DictReader(handle))
    return tuple(name for _, name in rows)


def tray_id(stem: str) -> str:
    """The tray a photo shows: its name without the trailing photo number (``1001a01`` → ``1001a``)."""
    return re.sub(r"\d+$", "", stem) or stem


def ground_truth_for(image: Path | None) -> Path | None:
    """The mask of a dataset image: ``…/XTest/x.jpg`` → ``…/yTest/x.png``, if it exists."""
    if image is None or not image.parent.name.startswith("X"):
        return None
    mask_dir = image.parent.with_name("y" + image.parent.name[1:])
    if not mask_dir.is_dir():
        return None
    for candidate in sorted(mask_dir.iterdir()):
        if candidate.stem == image.stem and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate
    return None


# --------------------------------------------------------------------------
# Images and masks
# --------------------------------------------------------------------------


def read_mask(path: Path) -> np.ndarray:
    """Class index per pixel (H, W) uint8; RGB masks must have three identical channels."""
    with Image.open(path) as opened:
        mask = np.array(opened)
    if mask.ndim == 3:
        if mask.shape[2] >= 3 and not (np.array_equal(mask[..., 0], mask[..., 1]) and np.array_equal(mask[..., 0], mask[..., 2])):
            raise ValueError(f"{path.name}: the mask's colour channels differ, so it is not a class-index mask.")
        mask = mask[..., 0]
    return mask.astype(np.uint8)


def food_mask(classes: np.ndarray) -> np.ndarray:
    """1 where the class is food (index ≥ 5), else 0."""
    return (classes >= FIRST_FOOD).astype(np.uint8)


def resize_image(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """RGB uint8 (H, W, 3) at ``size`` = (height, width), bilinear as in the notebook."""
    height, width = size
    rgb = image.convert("RGB")
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
    return np.array(rgb, dtype=np.uint8)


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A label mask at ``size`` = (height, width) with NEAREST, so only existing values occur."""
    height, width = size
    if mask.shape == (height, width):
        return mask.copy()
    return np.array(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST), dtype=np.uint8)


@dataclass(frozen=True)
class SegData:
    images: np.ndarray  # (N, H, W, 3) uint8
    masks: np.ndarray  # (N, H, W) uint8, 1 = food
    names: tuple[str, ...]  # file stems

    def __len__(self) -> int:
        return len(self.names)

    def subset(self, indices: np.ndarray) -> SegData:
        return SegData(self.images[indices], self.masks[indices], tuple(self.names[i] for i in indices))

    @property
    def trays(self) -> tuple[str, ...]:
        return tuple(sorted({tray_id(name) for name in self.names}))


def load_pairs(
    pairs: list[tuple[Path, Path]],
    size: tuple[int, int] = INPUT_SIZE,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    stage: str = "Reading images",
) -> SegData:
    """Images (bilinear) and food masks (NEAREST, then ≥ 5) at ``size``, all in memory."""
    height, width = size
    images = np.zeros((len(pairs), height, width, 3), dtype=np.uint8)
    masks = np.zeros((len(pairs), height, width), dtype=np.uint8)
    for index, (image_path, mask_path) in enumerate(pairs):
        if cancelled is not None and cancelled():
            raise LoadingCancelled
        with Image.open(image_path) as opened:
            images[index] = resize_image(opened, size)
        masks[index] = food_mask(resize_mask(read_mask(mask_path), size))
        if progress is not None and (index % 25 == 0 or index + 1 == len(pairs)):
            progress(stage, index + 1, len(pairs))
    return SegData(images, masks, tuple(image_path.stem for image_path, _ in pairs))


def split_by_tray(names: tuple[str, ...], val_trays: int, seed: int) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """(training indices, validation indices, held-out trays): whole trays go to validation."""
    trays = sorted({tray_id(name) for name in names})
    if not 1 <= val_trays < len(trays):
        raise ValueError(f"Validation needs between 1 and {len(trays) - 1} of the {len(trays)} trays.")
    held = tuple(sorted(np.random.default_rng(seed).choice(trays, size=val_trays, replace=False).tolist()))
    is_val = np.array([tray_id(name) in held for name in names])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val), held


def split_random(count: int, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The notebook's split: a seeded random ``fraction`` of the images for validation."""
    order = np.random.default_rng(seed).permutation(count)
    cut = int(fraction * count)
    return np.sort(order[cut:]), np.sort(order[:cut])


# --------------------------------------------------------------------------
# Scores (NumPy, for single images in the app)
# --------------------------------------------------------------------------


def dice_score(prediction: np.ndarray, truth: np.ndarray, eps: float = 1e-6) -> float:
    """2|P ∩ G| / (|P| + |G|) of two 0/1 masks; 1 when both are empty."""
    p, g = prediction.astype(bool), truth.astype(bool)
    return float((2 * np.logical_and(p, g).sum() + eps) / (p.sum() + g.sum() + eps))


def iou_score(prediction: np.ndarray, truth: np.ndarray, eps: float = 1e-6) -> float:
    """|P ∩ G| / |P ∪ G| of two 0/1 masks (Jaccard); IoU = Dice / (2 − Dice)."""
    p, g = prediction.astype(bool), truth.astype(bool)
    return float((np.logical_and(p, g).sum() + eps) / (np.logical_or(p, g).sum() + eps))


# --------------------------------------------------------------------------
# Passport
# --------------------------------------------------------------------------


@dataclass
class UNetPassport:
    """Everything needed to use a saved U-Net, and how it was made."""

    base: int  # channels of the first block (16 in the notebook)
    input_size: tuple[int, int]  # (height, width) the network takes
    threshold: float  # food probability above which a pixel is food
    classes: tuple[str, ...] = SEGMENT_CLASSES
    class_rule: str = f"food = dataset classes {FIRST_FOOD} and above; not food = background, tray, cutlery, form, straw"
    preprocessing: str = "RGB, resized to 208×128 (bilinear), pixels / 255; the mask is upsampled back to the image size"
    dataset: dict = field(default_factory=dict)  # folder, sample sizes, split, held-out trays
    training: dict = field(default_factory=dict)  # optimizer, epochs, loss, device, time
    history: dict[str, list[float]] = field(default_factory=dict)  # train_loss, val_dice per epoch
    best_epoch: int = 0
    test: dict = field(default_factory=dict)  # dice_mean, dice_std, iou_mean, n, per image
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_json(self) -> dict:
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        data["classes"] = list(self.classes)
        return {"format": PASSPORT_FORMAT, **data}

    @classmethod
    def from_json(cls, data: dict) -> UNetPassport:
        try:
            height, width = (int(v) for v in data["input_size"])
            return cls(
                base=int(data["base"]),
                input_size=(height, width),
                threshold=float(data["threshold"]),
                classes=tuple(str(c) for c in data.get("classes", SEGMENT_CLASSES)),
                class_rule=str(data.get("class_rule", "")),
                preprocessing=str(data.get("preprocessing", "")),
                dataset=dict(data.get("dataset", {})),
                training=dict(data.get("training", {})),
                history={k: [float(v) for v in values] for k, values in data.get("history", {}).items()},
                best_epoch=int(data.get("best_epoch", 0)),
                test=dict(data.get("test", {})),
                created=str(data.get("created", "")),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Not a U-Net passport ({error}).") from error


def passport_path(path: Path) -> Path:
    """The passport for a model folder, its ``model.pt`` or the passport itself."""
    path = Path(path)
    return path / PASSPORT_FILE if path.is_dir() else path.with_name(PASSPORT_FILE)


def save_passport(passport: UNetPassport, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PASSPORT_FILE
    path.write_text(json.dumps(passport.to_json(), indent=2), encoding="utf-8")
    return path


def load_passport(path: Path) -> UNetPassport:
    """Read the passport beside a U-Net; ``ValueError`` if it is missing or not one."""
    path = passport_path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"No {PASSPORT_FILE} beside the model in {path.parent}.") from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path.name} is not a readable passport.") from error
    if not isinstance(data, dict) or data.get("format") != PASSPORT_FORMAT:
        raise ValueError(f"{path.name} is not a U-Net passport.")
    return UNetPassport.from_json(data)
