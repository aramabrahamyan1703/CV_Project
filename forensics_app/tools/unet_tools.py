"""Train a U-Net on the tray food images and segment an image with it (Set 11.1).

*U-Net training* ("train a model and save") reads TrayDataset, trains the
notebook's U-Net to mark food pixels, keeps the epoch with the best
validation Dice, measures Dice on the 8 test trays once, and saves
``model.pt`` with a ``passport.json`` to ``data/tray/models/unet_food/``.
By default validation holds out whole trays (3 of the 17), because the
training photos are 73 shots of each tray and a random split (the notebook's,
one tick away) would validate on trays the network has already seen.

*U-Net segmentation* ("load a model and test") segments the working image
and shows it as on the slide: the original, the segmentation mask and the
mask laid over the image, plus the food probability. When the image is a
dataset photo (``…/XTest/x.jpg`` with ``…/yTest/x.png``), or a mask file is
chosen, it also shows the ground truth, a map of correct / false / missed
pixels, and that image's Dice and IoU.

Measured on an Apple M3 Pro (MPS): an epoch over ~1,000 photos at 128×208
takes ~9 s, so the default 15 epochs take about 2 minutes.

PyTorch is imported only when a tool runs, so the app opens without it.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .face_recognition import to_figure_image
from .param_dialog import FileChooser, FolderChooser, IntField, ParamDialog, ProgressWindow, parse_int_fields
from .unet_data import (
    DEFAULT_MODEL_DIR,
    INPUT_SIZE,
    TRAY_DIR,
    WEIGHTS_FILE,
    LoadingCancelled,
    SegData,
    UNetPassport,
    dataset_pairs,
    food_mask,
    ground_truth_for,
    iou_score,
    dice_score,
    load_pairs,
    load_passport,
    read_mask,
    resize_mask,
    split_by_tray,
    split_random,
    tray_id,
)


INSTALL_HINT = (
    "The U-Net tools need PyTorch.\n\n"
    "Install it with  python -m pip install -r requirements.txt  (see README)."
)
MODEL_TYPES = [("U-Net weights", "*.pt"), ("All files", "*.*")]
MASK_TYPES = [("Masks", "*.png *.bmp"), ("All files", "*.*")]
TRAIN_FIELDS = (
    IntField("Epochs", 15, 200, "passes over the training photos"),
    IntField("Batch", 16, 64, "photos per step"),
    IntField("Validation trays", 3, 8, "whole trays held out (of 17)"),
)
SEGMENT_FIELDS = (
    IntField("Threshold", 50, 99, "% food probability to call a pixel food"),
    IntField("Overlay opacity", 45, 95, "% of the mask colour over the image", minimum=5),
)
RANDOM_VAL_FRACTION = 0.15  # the notebook's split
SEED = 42  # the notebook's
SECONDS_PER_PHOTO_EPOCH = {"mps": 0.0072}  # measured on an M3 Pro (reading and testing included); other devices: no estimate

# Colours of the error map: correct food, food predicted where there is none, food missed.
TP_COLOUR, FP_COLOUR, FN_COLOUR = (40, 190, 60), (230, 50, 50), (40, 110, 255)

_last_model: Path | None = None


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def best_device() -> str:
    if not torch_available():
        return "cpu"
    from .unet import best_device as device

    return device()


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------


def error_map(image: np.ndarray, prediction: np.ndarray, truth: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """``image`` with correct food green, false food red and missed food blue."""
    out = image.astype(np.float32).copy()
    p, g = prediction.astype(bool), truth.astype(bool)
    for region, colour in ((p & g, TP_COLOUR), (p & ~g, FP_COLOUR), (~p & g, FN_COLOUR)):
        out[region] = (1 - alpha) * out[region] + alpha * np.array(colour, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def _rgb(colour: tuple[int, int, int]) -> tuple[float, float, float]:
    red, green, blue = (c / 255 for c in colour)
    return red, green, blue


ERROR_LEGEND = [
    Patch(color=_rgb(TP_COLOUR), label="correct food"),
    Patch(color=_rgb(FP_COLOUR), label="false food"),
    Patch(color=_rgb(FN_COLOUR), label="missed food"),
]


def render_training(passport: UNetPassport, test: SegData, predictions: np.ndarray, title: str) -> Image.Image:
    """Loss and validation Dice per epoch above the test trays with their error maps."""
    count = len(test)
    columns = 4
    rows = -(-count // columns)
    figure = Figure(figsize=(13, 3.4 + 2.1 * rows), dpi=110, layout="constrained")
    grid = figure.add_gridspec(1 + rows, columns, height_ratios=[1.5] + [1] * rows)
    ax_loss, ax_dice = figure.add_subplot(grid[0, :2]), figure.add_subplot(grid[0, 2:])
    history = passport.history
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    ax_loss.plot(epochs, history.get("train_loss", []), marker="o", markersize=3)
    ax_loss.set_title("Training loss (BCE + 1 − soft Dice)")
    ax_dice.plot(epochs, history.get("val_dice", []), marker="o", markersize=3, label="validation")
    if passport.best_epoch:
        best = history["val_dice"][passport.best_epoch - 1]
        ax_dice.plot([passport.best_epoch], [best], marker="*", markersize=14, color="tab:orange",
                     linestyle="none", label=f"kept: epoch {passport.best_epoch} ({best:.3f})")
    if passport.test.get("dice_mean") is not None:
        ax_dice.axhline(passport.test["dice_mean"], color="tab:green", linestyle=":",
                        label=f"test {passport.test['dice_mean']:.3f} (n = {passport.test['n']})")
    ax_dice.set_title("Dice (threshold 0.5)")
    ax_dice.legend(fontsize=8, loc="lower right")
    for axis in (ax_loss, ax_dice):
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    for index in range(rows * columns):
        axis = figure.add_subplot(grid[1 + index // columns, index % columns])
        axis.axis("off")
        if index < count:
            axis.imshow(error_map(test.images[index], predictions[index], test.masks[index]))
            axis.set_title(f"{test.names[index]} · Dice {dice_score(predictions[index], test.masks[index]):.3f}", fontsize=9)
    figure.legend(handles=ERROR_LEGEND, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    figure.suptitle(title, fontsize=11)
    return to_figure_image(figure)


@dataclass(frozen=True)
class Segmentation:
    probability: np.ndarray  # (H, W) float32, food probability at the image's size
    mask: np.ndarray  # (H, W) uint8, 1 = food
    truth: np.ndarray | None  # (H, W) uint8 ground-truth food mask, if known


def render_segmentation(image: np.ndarray, result: Segmentation, threshold: float, opacity: float, title: str) -> Image.Image:
    """The slide's Original / Segmentation Mask / Overlayed Mask, with probability and ground truth."""
    with_truth = result.truth is not None
    figure = Figure(figsize=(15, 7.2) if with_truth else (17, 3.9), dpi=100, layout="constrained")
    axes = figure.subplots(2, 3) if with_truth else figure.subplots(1, 4)
    flat = list(np.ravel(axes))
    order = [0, 1, 2, 3] if with_truth else [0, 2, 3, 1]  # original, mask, overlay, probability
    ax_image, ax_mask, ax_overlay, ax_probability = (flat[i] for i in order)
    ax_image.imshow(image)
    ax_image.set_title("Original Image")
    ax_mask.imshow(result.mask, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax_mask.set_title(f"Segmentation Mask ({result.mask.mean():.1%} food)")
    ax_overlay.imshow(image)
    ax_overlay.imshow(result.mask, cmap="viridis", vmin=0, vmax=1, alpha=opacity, interpolation="nearest")
    ax_overlay.set_title("Overlayed Mask")
    shown = ax_probability.imshow(result.probability, cmap="magma", vmin=0, vmax=1)
    ax_probability.contour(result.probability, levels=[threshold], colors="cyan", linewidths=0.8)
    ax_probability.set_title(f"Food probability (cyan: threshold {threshold:.2f})")
    figure.colorbar(shown, ax=ax_probability, fraction=0.035)
    if with_truth:
        assert result.truth is not None
        ax_truth, ax_errors = flat[4], flat[5]
        ax_truth.imshow(result.truth, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax_truth.set_title(f"Ground truth ({result.truth.mean():.1%} food)")
        ax_errors.imshow(error_map(image, result.mask, result.truth))
        ax_errors.set_title(
            f"Dice {dice_score(result.mask, result.truth):.3f} · IoU {iou_score(result.mask, result.truth):.3f}"
        )
        ax_errors.legend(handles=ERROR_LEGEND, loc="lower right", fontsize=8, framealpha=0.85)
    figure.suptitle(title, fontsize=11)
    return to_figure_image(figure)


def passport_rows(passport: UNetPassport) -> dict[str, str]:
    """The passport as label -> text rows for the details panel."""
    dataset, training, test = passport.dataset, passport.training, passport.test
    rows = {
        "Model": f"U-Net, base {passport.base} channels, {training.get('parameters', '?'):,} parameters"
        if isinstance(training.get("parameters"), int) else f"U-Net, base {passport.base} channels",
        "Task": "food vs not food: " + passport.class_rule,
        "Input": f"{passport.input_size[1]}×{passport.input_size[0]} px · {passport.preprocessing}",
        "Dataset": f"{dataset.get('train_samples', '?')} train · {dataset.get('val_samples', '?')} validation · "
        f"{dataset.get('test_samples', '?')} test photos",
        "Validation": str(dataset.get("split", "?")),
    }
    if training:
        rows["Training"] = (
            f"{training.get('epochs_done', '?')} of {training.get('epochs', '?')} epochs · Adam lr "
            f"{training.get('learning_rate', '?')} · batch {training.get('batch_size', '?')} · "
            f"{training.get('loss', '')} · {training.get('augmentation', '')} · {training.get('device', '?')}, "
            f"{training.get('seconds', 0) / 60:.1f} min"
        )
    if passport.best_epoch and passport.history.get("val_dice"):
        rows["Kept epoch"] = f"{passport.best_epoch} (validation Dice {passport.history['val_dice'][passport.best_epoch - 1]:.3f})"
    if test.get("dice_mean") is not None:
        rows["Test Dice"] = f"{test['dice_mean']:.3f} ± {test['dice_std']:.3f} (n = {test['n']} trays) · IoU {test['iou_mean']:.3f}"
    if "framework" in training:
        rows["Framework"] = str(training["framework"])
    if passport.created:
        rows["Created"] = passport.created.replace("T", " ")
    return rows


def describe_dataset(root: Path) -> str:
    try:
        train, test = dataset_pairs(root)
    except ValueError as error:
        return str(error)
    trays = {tray_id(image.stem) for image, _ in train}
    return f"{len(train):,} training photos of {len(trays)} trays · {len(test)} test photos"


def describe_model(path: Path) -> str:
    try:
        passport = load_passport(path)
    except ValueError as error:
        return str(error)
    parts = [f"U-Net · trained {passport.created.replace('T', ' ')}"]
    if passport.test.get("dice_mean") is not None:
        parts.append(f"test Dice {passport.test['dice_mean']:.3f} (n = {passport.test['n']})")
    return " · ".join(parts)


def default_model() -> Path | None:
    for folder in (_last_model, DEFAULT_MODEL_DIR):
        if folder is not None and (folder / WEIGHTS_FILE).is_file():
            return folder / WEIGHTS_FILE
    return None


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class UNetTrainRequest:
    root: Path
    epochs: int
    batch_size: int
    tray_split: bool  # hold out whole trays (else the notebook's random 15%)
    val_trays: int
    device: str
    output: Path
    seed: int = SEED


@dataclass(frozen=True)
class UNetTrainOutcome:
    folder: Path
    passport: UNetPassport
    test: SegData
    predictions: np.ndarray  # (N, H, W) 0/1 test masks at the network size
    seconds: float


def run_training(request: UNetTrainRequest, progress, cancelled) -> UNetTrainOutcome | None:
    """Read the data, train, test and save; ``None`` if cancelled before an epoch finished."""
    from . import unet

    started = time.perf_counter()
    train_pairs, test_pairs = dataset_pairs(request.root)
    try:
        everything = load_pairs(train_pairs, INPUT_SIZE, progress, cancelled, "Reading training photos")
        test = load_pairs(test_pairs, INPUT_SIZE, progress, cancelled, "Reading test photos")
    except LoadingCancelled:
        return None
    if request.tray_split:
        train_idx, val_idx, held = split_by_tray(everything.names, request.val_trays, request.seed)
        split = f"{len(held)} whole trays held out ({', '.join(held)}), seed {request.seed}"
    else:
        train_idx, val_idx = split_random(len(everything), RANDOM_VAL_FRACTION, request.seed)
        held = ()
        split = f"random {RANDOM_VAL_FRACTION:.0%} of the photos (as the notebook; trays on both sides), seed {request.seed}"
    train_set, val_set = everything.subset(train_idx), everything.subset(val_idx)

    model = unet.build_model(seed=request.seed)
    config = unet.UNetTrainConfig(request.epochs, request.batch_size, seed=request.seed, device=request.device)
    try:
        result = unet.train(model, train_set, val_set, config, progress, cancelled)
    except unet.TrainingCancelled:
        return None
    progress("Testing on the test trays…", 0, 0)
    test_dice = unet.evaluate(model, test, config.batch_size, request.device)
    assert test_dice is not None
    predictions = unet.predict_masks(model, test.images, config.batch_size, request.device, threshold=0.5)
    test_iou = np.array([iou_score(p, g) for p, g in zip(predictions, test.masks)])
    passport = unet.passport_for(
        model, request.root, train_set, val_set, test, split, held, config, result, test_dice, test_iou
    )
    unet.save_model(model, passport, request.output)
    return UNetTrainOutcome(request.output, passport, test, predictions, time.perf_counter() - started)


class UNetTrainingTool(ForensicsTool):
    tool_id = "unet_training"
    produces_figure = True
    requires_image = False
    title = "U-Net training"
    category = "Segmentation"
    description = "Train the notebook's U-Net to segment food on TrayDataset and save it with its passport (Set 11.1)."

    def __init__(self) -> None:
        self._root = TRAY_DIR

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        global _last_model
        if not torch_available():
            messagebox.showinfo(self.title, INSTALL_HINT, parent=parent)
            return None
        request = self._ask_params(parent)
        if request is None:
            return None
        from .cnn_features import Worker

        worker = Worker(lambda progress, cancelled: run_training(request, progress, cancelled))
        window = ProgressWindow(parent, title="Training the U-Net…", total=1)
        worker.start()
        try:
            while worker.is_alive():
                done, total, text = worker.status()
                if not window.cancelled:
                    if not window.step(done, text, total):
                        worker.request_stop()
                else:
                    worker.request_stop()
                    window.note(f"{text}\nStopping: keeping the best epoch so far, then testing and saving…")
                worker.join(0.1)
        finally:
            window.close()
        if worker.error is not None:
            messagebox.showinfo(self.title, f"Training failed: {worker.error}", parent=parent)
            return None
        if worker.result is None:
            messagebox.showinfo(self.title, "Cancelled before the first epoch finished; nothing was saved.", parent=parent)
            return None
        outcome: UNetTrainOutcome = worker.result
        _last_model = outcome.folder
        return self._result(request, outcome)

    def _result(self, request: UNetTrainRequest, outcome: UNetTrainOutcome) -> ToolResult:
        passport = outcome.passport
        test = passport.test
        best = passport.history["val_dice"][passport.best_epoch - 1]
        title = (
            f"U-Net, food vs not food: kept epoch {passport.best_epoch} (validation Dice {best:.3f}); "
            f"test Dice {test['dice_mean']:.3f} ± {test['dice_std']:.3f} on {test['n']} trays"
        )
        details: dict[str, object] = {"Operation": self.title}
        details.update(passport_rows(passport))
        for name, value in test.get("per_image", {}).items():
            details[f"  {name}"] = f"Dice {value:.3f}"
        details["Weights"] = str(outcome.folder / WEIGHTS_FILE)
        details["Passport"] = str(outcome.folder / "passport.json")
        details["Time"] = f"{outcome.seconds / 60:.1f} min"
        stopped = " (stopped early)" if passport.training.get("cancelled") else ""
        return ToolResult(
            image=render_training(passport, outcome.test, outcome.predictions, title),
            message=f"Trained the U-Net{stopped}: validation Dice {best:.3f} (epoch {passport.best_epoch}), "
            f"test Dice {test['dice_mean']:.3f} on {test['n']} trays; saved to {outcome.folder.name}/.",
            details=details,
        )

    def _ask_params(self, parent: tk.Misc | None) -> UNetTrainRequest | None:
        dialog: ParamDialog[UNetTrainRequest] = ParamDialog(
            parent,
            title=self.title,
            intro="Train the notebook's U-Net (482,737 parameters) to mark food pixels on the tray photos "
            "and save it with its passport. The epoch with the best validation Dice is kept; the 8 "
            "test trays are scored once at the end. Cancel keeps the best epoch so far.",
            action="Train",
        )
        chooser = FolderChooser(
            dialog,
            dialog.section("Dataset"),
            prompt="Choose the TrayDataset folder (with XTrain, yTrain, XTest, yTest).",
            describe=describe_dataset,
            initial=self._root,
        )
        frame = dialog.section("Training")
        tray_var = dialog.checkbox(
            frame, "Hold out whole trays for validation", default=True,
            hint="untick: random 15% of the photos, as in the notebook",
        )
        variables = dialog.int_fields(frame, TRAIN_FIELDS)
        device = best_device()
        counts: dict[Path, tuple[int, int, int]] = {}

        def validate() -> tuple[UNetTrainRequest, str]:
            root = chooser.require()
            if root not in counts:
                train, test = dataset_pairs(root)
                counts[root] = (len(train), len(test), len({tray_id(image.stem) for image, _ in train}))
            n_train, n_test, n_trays = counts[root]
            epochs, batch, val_trays = parse_int_fields(TRAIN_FIELDS, tuple(v.get() for v in variables))
            tray_split = bool(tray_var.get())
            if tray_split and val_trays >= n_trays:
                raise ValueError(f"Hold out fewer than the {n_trays} trays.")
            request = UNetTrainRequest(root, epochs, batch, tray_split, val_trays, device, DEFAULT_MODEL_DIR)
            parts = [f"{n_train:,} photos ({n_trays} trays) · {n_test} test", device]
            per = SECONDS_PER_PHOTO_EPOCH.get(device)
            if per is not None:
                seconds = epochs * n_train * per
                parts.append("under a minute" if seconds < 60 else f"about {seconds / 60:.0f} min")
            replaces = " (replaces the saved model)" if (DEFAULT_MODEL_DIR / WEIGHTS_FILE).is_file() else ""
            parts.append(f"saves data/tray/models/{DEFAULT_MODEL_DIR.name}/{replaces}")
            return request, " · ".join(parts)

        request = dialog.show(validate)
        if request is not None:
            self._root = request.root
        return request


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentParams:
    weights: Path
    truth: Path | None
    threshold: float
    opacity: float


def truth_for_image(path: Path, size: tuple[int, int]) -> tuple[np.ndarray, bool]:
    """The food mask of ``path`` at ``size`` = (height, width), and whether it had to be resized."""
    classes = read_mask(path)
    resized = classes.shape != size
    return food_mask(resize_mask(classes, size)), resized


class UNetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    produces_figure = True
    title = "U-Net segmentation"
    category = "Segmentation"
    description = "Load a trained U-Net and segment the food in the image; compare with its mask if known (Set 11.1)."

    def __init__(self) -> None:
        self._weights: Path | None = None

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if not torch_available():
            messagebox.showinfo(self.title, INSTALL_HINT, parent=parent)
            return None
        source = document.current
        assert source is not None
        guess = ground_truth_for(document.path)
        params = self._ask_params(parent, guess)
        if params is None:
            return None
        from . import unet

        try:
            model, passport = unet.load_model(params.weights)
        except ValueError as error:
            messagebox.showinfo(self.title, str(error), parent=parent)
            return None
        image = np.array(source.convert("RGB"), dtype=np.uint8)
        started = time.perf_counter()
        probability = unet.food_probability(model, image, passport.input_size)
        elapsed = time.perf_counter() - started
        mask = (probability > params.threshold).astype(np.uint8)
        truth, resized = (None, False)
        if params.truth is not None:
            try:
                truth, resized = truth_for_image(params.truth, image.shape[:2])
            except (ValueError, OSError) as error:
                messagebox.showinfo(self.title, f"Could not read the mask: {error}", parent=parent)
                return None
        result = Segmentation(probability, mask, truth)
        name = document.path.name if document.path is not None else "image"
        details: dict[str, object] = {
            "Operation": self.title,
            "Weights": str(params.weights),
            "Food": f"{mask.mean():.1%} of the pixels ({int(mask.sum()):,})",
            "Threshold": f"{params.threshold:.2f} (trained and scored at {passport.threshold:.2f})",
        }
        if truth is not None:
            assert params.truth is not None
            p, g = mask.astype(bool), truth.astype(bool)
            details["Ground truth"] = f"{params.truth.name}: {truth.mean():.1%} food" + (" (resized to the image)" if resized else "")
            details["Dice"] = f"{dice_score(mask, truth):.3f}"
            details["IoU"] = f"{iou_score(mask, truth):.3f}"
            details["Pixel accuracy"] = f"{np.mean(p == g):.3f}"
            details["Correct · false · missed"] = f"{int((p & g).sum()):,} · {int((p & ~g).sum()):,} · {int((~p & g).sum()):,} px"
            if document.is_modified:
                details["Note"] = "The image was edited; the mask fits the original photo."
        details.update(passport_rows(passport))
        details["Time"] = f"{elapsed * 1000:.0f} ms"
        message = f"Food on {mask.mean():.1%} of the image"
        if truth is not None:
            message += f"; Dice {dice_score(mask, truth):.3f}, IoU {iou_score(mask, truth):.3f} against {params.truth.name if params.truth else 'the mask'}"
        return ToolResult(
            image=render_segmentation(image, result, params.threshold, params.opacity, f"{name} · U-Net food segmentation"),
            message=message + ".",
            details=details,
        )

    def _ask_params(self, parent: tk.Misc | None, truth: Path | None) -> SegmentParams | None:
        dialog: ParamDialog[SegmentParams] = ParamDialog(
            parent,
            title=self.title,
            intro="Segment the food in the image with a U-Net saved by U-Net training. A dataset photo's "
            "mask (…/yTest/x.png for …/XTest/x.jpg) is found by itself; any other mask can be chosen.",
            action="Segment",
        )
        chooser = FileChooser(
            dialog,
            dialog.section("Model"),
            prompt="Choose a model.pt saved by U-Net training.",
            filetypes=MODEL_TYPES,
            describe=describe_model,
            initial=self._weights or default_model(),
        )
        truth_chooser = FileChooser(
            dialog,
            dialog.section("Ground truth (optional)"),
            prompt="Choose the image's mask.",
            filetypes=MASK_TYPES,
            describe=lambda path: "class-index mask: food = classes 5 and above" if path.is_file() else "file not found",
            initial=truth,
        )
        variables = dialog.int_fields(dialog.section("Display"), SEGMENT_FIELDS)

        def validate() -> tuple[SegmentParams, str]:
            weights = chooser.require()
            load_passport(weights)
            truth_path = truth_chooser.require() if truth_chooser.path is not None else None
            threshold, opacity = parse_int_fields(SEGMENT_FIELDS, tuple(v.get() for v in variables))
            readout = f"threshold {threshold / 100:.2f} · " + (f"vs {truth_path.name}" if truth_path else "no ground truth")
            return SegmentParams(weights, truth_path, threshold / 100, opacity / 100), readout

        params = dialog.show(validate)
        if params is not None:
            self._weights = params.weights
        return params
