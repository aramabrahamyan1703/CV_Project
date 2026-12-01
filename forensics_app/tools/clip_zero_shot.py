"""Zero-shot classification with CLIP: any classes, any text (Set 10.1).

CLIP (OpenAI, 2021) has an image encoder and a text encoder trained so that a
picture and its caption land close together in one embedding space. A
classifier then needs no training: write a sentence for each class, embed the
image and the sentences, and take a softmax over the scaled cosine
similarities. Change the sentences and you have a different classifier.

The class list is free text, one class per line:

* ``cat`` -- the template turns it into a sentence (``a photo of a cat.``);
* ``cat: a blurry photo of my cat`` -- that sentence, as written, for this class;
* several sentences separated by ``|`` (in a line or in the template) are
  embedded separately and averaged into one class embedding, the CLIP paper's
  *prompt ensembling*.

The figure shows the image, the 224×224 centre crop CLIP actually gets, and
every class's probability. The details also list each class's raw cosine
similarity: the softmax always sums to 100% over the classes given, even when
none of them fits the image, while the similarity does not depend on the
other classes.

Follows the course notebook ``CLIP_playground.ipynb`` (Hugging Face
``transformers``). The model is downloaded from the Hugging Face Hub on first
use (ViT-B/32 about 600 MB, ViT-L/14 about 1.7 GB) and stays in memory while
the same model and device are used, so classifying again is fast.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .face_recognition import to_figure_image
from .param_dialog import ParamDialog, ProgressWindow


MODELS = {  # label -> Hugging Face repository
    "ViT-B/32 (fast, ~600 MB)": "openai/clip-vit-base-patch32",
    "ViT-L/14 (better, slower, ~1.7 GB)": "openai/clip-vit-large-patch14",
}
DEFAULT_MODEL = next(iter(MODELS))
DEFAULT_TEMPLATE = "a photo of a {}."
PLACEHOLDER = "{}"
PROMPT_SEPARATOR = "|"
MAX_CLASSES = 200
MAX_PROMPTS = 1000
MAX_BARS = 30  # more classes than this: the chart shows the most likely ones

INSTALL_HINT = (
    "CLIP zero-shot classification needs PyTorch and Hugging Face transformers.\n\n"
    "Install them with  python -m pip install -r requirements.txt  (see README)."
)

# The notebook's examples, plus one for this app. Choosing one fills the class
# list and the template; the user may then edit both freely.
PRESETS: dict[str, tuple[str, str]] = {
    "Animals": (DEFAULT_TEMPLATE, "cat\ndog\ntiger\nrabbit\nfox\nowl"),
    "Counting cats": ("a photo of {}.", "one cat\ntwo cats\nthree cats\nno cats"),
    "Drinks": (DEFAULT_TEMPLATE, "coffee\ntea\nsoup\nhot chocolate"),
    "Where are the cats?": ("a photo of cats {}.", "on a sofa\non the grass\nin a car\non a bed"),
    "Picture style": ("a {} of cats.", "photo\npainting\ncartoon\npencil sketch"),
    "Image origin (own sentences)": (
        DEFAULT_TEMPLATE,
        "camera photo: a real photograph taken with a camera | an unedited photo\n"
        "AI-generated: an AI-generated image | a computer-generated rendering\n"
        "screenshot: a screenshot of a computer screen\n"
        "scanned document: a scanned paper document\n"
        "drawing: a hand-made drawing or painting",
    ),
    "Prompt ensemble": (
        "a photo of a {}. | a close-up photo of a {}. | a good photo of a {}. | "
        "a cropped photo of a {}. | a picture of a {}.",
        "coffee\ntea\nsoup\nhot chocolate",
    ),
}
DEFAULT_PRESET = "Animals"

_loaded: dict[str, Any] = {}  # "key" -> repo|device, "value" -> ClipModel


# --------------------------------------------------------------------------- #
# Class list parsing (no PyTorch needed)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ClassPrompts:
    """One class: its name and the sentence(s) whose embeddings stand for it."""

    label: str
    prompts: tuple[str, ...]
    own: bool  # True when the line gave its own sentences, False when the template did


def split_prompts(text: str) -> tuple[str, ...]:
    """``"a | b"`` -> ``("a", "b")``, dropping empty pieces."""
    return tuple(piece.strip() for piece in text.split(PROMPT_SEPARATOR) if piece.strip())


def parse_templates(text: str) -> tuple[str, ...]:
    """The template(s); each needs one ``{}`` where the class name goes."""
    templates = split_prompts(text)
    if not templates:
        raise ValueError("Write a template, e.g. “a photo of a {}.”")
    for template in templates:
        if PLACEHOLDER not in template:
            raise ValueError(f"The template “{template}” needs {{}} where the class name goes.")
    return templates


def fill(sentence: str, label: str) -> str:
    """Put ``label`` into every ``{}`` (plain replace: other braces are kept as typed)."""
    return sentence.replace(PLACEHOLDER, label)


def parse_classes(text: str, templates: tuple[str, ...]) -> list[ClassPrompts]:
    """One class per non-empty line; ``#`` starts a comment line.

    ``label`` uses every template; ``label: sentence | sentence`` uses those
    sentences (a ``{}`` in them is replaced by the label too). The label is
    the text before the first colon, so it cannot itself contain a colon.
    """
    classes: list[ClassPrompts] = []
    seen: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        label, colon, rest = line.partition(":")
        label = label.strip()
        if not label:
            raise ValueError(f"Line {number} has no class name before the colon.")
        if colon:
            prompts = tuple(fill(p, label) for p in split_prompts(rest))
            if not prompts:
                raise ValueError(f"Line {number}: write a sentence after “{label}:” or drop the colon.")
        else:
            prompts = tuple(fill(t, label) for t in templates)
        key = label.casefold()
        if key in seen:
            raise ValueError(f"“{label}” is listed twice (lines {seen[key]} and {number}).")
        seen[key] = number
        classes.append(ClassPrompts(label, prompts, bool(colon)))
    if len(classes) < 2:
        raise ValueError("List at least two classes, one per line: the softmax picks among them.")
    if len(classes) > MAX_CLASSES:
        raise ValueError(f"At most {MAX_CLASSES} classes (got {len(classes)}).")
    total = sum(len(c.prompts) for c in classes)
    if total > MAX_PROMPTS:
        raise ValueError(f"At most {MAX_PROMPTS} sentences in all (got {total}).")
    return classes


def prompt_summary(classes: list[ClassPrompts], templates: tuple[str, ...]) -> str:
    """How the sentences were made, for the chart title and the details."""
    from_template = [c for c in classes if not c.own]
    if not from_template:
        return "own sentences"
    shown = f'template: "{templates[0]}"' if len(templates) == 1 else f"{len(templates)} templates averaged"
    return shown if len(from_template) == len(classes) else f"{shown} + own sentences"


# --------------------------------------------------------------------------- #
# Zero-shot scores from embeddings (no PyTorch needed)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ZeroShotResult:
    labels: tuple[str, ...]
    probabilities: np.ndarray  # (C,), sums to 1
    similarities: np.ndarray  # (C,), cosine similarity of the image and each class embedding
    logit_scale: float  # CLIP's learned temperature, exp(logit_scale) (100 for the OpenAI models)

    def ranking(self) -> list[tuple[str, float, float]]:
        """``(label, probability, cosine)`` for every class, most likely first."""
        order = np.argsort(-self.probabilities, kind="stable")
        return [(self.labels[i], float(self.probabilities[i]), float(self.similarities[i])) for i in order]


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def zero_shot_scores(
    image_embedding: np.ndarray,
    prompt_embeddings: np.ndarray,
    classes: list[ClassPrompts],
    logit_scale: float,
) -> ZeroShotResult:
    """The notebook's ``zero_shot`` / ``zero_shot_ensemble`` on precomputed embeddings.

    ``prompt_embeddings`` holds one row per sentence, in the order of
    ``classes`` and their prompts. Each class embedding is the mean of its
    normalised sentence embeddings, normalised again; the logits are
    ``logit_scale × cosine`` and the probabilities their softmax.
    """
    expected = sum(len(c.prompts) for c in classes)
    if prompt_embeddings.shape[0] != expected:
        raise ValueError(f"Expected {expected} sentence embeddings, got {prompt_embeddings.shape[0]}.")
    image = _unit(np.asarray(image_embedding, dtype=np.float64).reshape(-1))
    prompts = _unit(np.asarray(prompt_embeddings, dtype=np.float64))
    class_rows, start = [], 0
    for item in classes:
        class_rows.append(prompts[start : start + len(item.prompts)].mean(axis=0))
        start += len(item.prompts)
    similarities = _unit(np.stack(class_rows)) @ image
    logits = logit_scale * similarities
    exp = np.exp(logits - logits.max())
    return ZeroShotResult(
        tuple(c.label for c in classes), exp / exp.sum(), similarities, float(logit_scale)
    )


# --------------------------------------------------------------------------- #
# The CLIP model (PyTorch + transformers, imported lazily)
# --------------------------------------------------------------------------- #


def clip_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


def model_cached(repo: str) -> bool:
    """Whether the Hugging Face cache already holds ``repo`` (so no download)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if isinstance(try_to_load_from_cache(repo, filename), str):
            return True
    return False


def best_device() -> str:
    from .cnn_training import best_device as device

    return device()


class ClipModel:
    """A CLIP model and its processor, returning normalised NumPy embeddings."""

    def __init__(self, repo: str, device: str = "cpu") -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.repo = repo
        self.device = device
        self._torch = torch
        self.model = CLIPModel.from_pretrained(repo).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(repo)
        self.logit_scale = float(self.model.logit_scale.exp().item())
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @staticmethod
    def _as_tensor(output):
        # Newer transformers versions may return an output object instead of a tensor.
        return output if hasattr(output, "shape") else output.pooler_output

    def _normalised(self, features) -> np.ndarray:
        features = self._as_tensor(features)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float().cpu().numpy()

    def embed_image(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        """``(embedding (D,), what CLIP saw as (H, W, 3) uint8)``."""
        inputs = self.processor(images=[image.convert("RGB")], return_tensors="pt")
        pixels = inputs["pixel_values"]
        with self._torch.no_grad():
            features = self.model.get_image_features(pixel_values=pixels.to(self.device))
        return self._normalised(features)[0], self._seen(pixels[0].numpy())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """One normalised row per sentence; sentences over 77 tokens are cut."""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            features = self.model.get_text_features(**inputs)
        return self._normalised(features)

    def _seen(self, pixels: np.ndarray) -> np.ndarray:
        """Undo the processor's normalisation: the crop CLIP got, as an RGB image."""
        image_processor = getattr(self.processor, "image_processor", self.processor)
        mean = np.asarray(image_processor.image_mean, dtype=np.float32)[:, None, None]
        std = np.asarray(image_processor.image_std, dtype=np.float32)[:, None, None]
        rgb = (pixels * std + mean).transpose(1, 2, 0)
        return (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)

    def classify(self, image: Image.Image, classes: list[ClassPrompts]) -> tuple[ZeroShotResult, np.ndarray]:
        image_embedding, seen = self.embed_image(image)
        sentences = [p for item in classes for p in item.prompts]
        result = zero_shot_scores(image_embedding, self.embed_texts(sentences), classes, self.logit_scale)
        return result, seen


def load_cached(repo: str, device: str) -> ClipModel:
    """The CLIP model for ``repo`` on ``device``, loaded once and kept in memory."""
    key = f"{repo}|{device}"
    if _loaded.get("key") != key:
        _loaded.clear()
        _loaded["value"] = ClipModel(repo, device)
        _loaded["key"] = key
    return _loaded["value"]


def is_loaded(repo: str, device: str) -> bool:
    return _loaded.get("key") == f"{repo}|{device}"


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #


def short_model_name(repo: str) -> str:
    for label, value in MODELS.items():
        if value == repo:
            return "CLIP " + label.split(" ")[0]
    return repo


def render_zero_shot(
    image: Image.Image,
    seen: np.ndarray | None,
    result: ZeroShotResult,
    *,
    summary: str,
    model: str,
) -> Image.Image:
    """The image, the crop CLIP saw, and a bar per class (most likely on top)."""
    ranking = result.ranking()
    shown = ranking[:MAX_BARS]
    height = max(3.6, 0.36 * len(shown) + 1.4)
    panels = 3 if seen is not None else 2
    figure = Figure(figsize=(4.0 * panels + 1.5, height), dpi=110, layout="constrained")
    grid = figure.add_gridspec(1, panels, width_ratios=[1] * (panels - 1) + [1.6])
    ax_image = figure.add_subplot(grid[0, 0])
    ax_image.imshow(np.asarray(image.convert("RGB")))
    ax_image.set_title(f"Image ({image.width}×{image.height})", fontsize=10)
    ax_image.axis("off")
    if seen is not None:
        ax_seen = figure.add_subplot(grid[0, 1])
        ax_seen.imshow(seen)
        ax_seen.set_title(f"What CLIP gets: {seen.shape[1]}×{seen.shape[0]} centre crop", fontsize=10)
        ax_seen.axis("off")

    ax_bars = figure.add_subplot(grid[0, -1])
    names = [name for name, _, _ in shown][::-1]
    values = [p for _, p, _ in shown][::-1]
    colours = ["tab:gray"] * (len(shown) - 1) + ["tab:blue"]
    bars = ax_bars.barh(names, values, color=colours)
    ax_bars.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=9)
    ax_bars.set_xlim(0, 1.12)
    ax_bars.set_xlabel("probability")
    count = f"top {len(shown)} of {len(ranking)} classes · " if len(shown) < len(ranking) else ""
    ax_bars.set_title(f"{count}{summary}", fontsize=10)
    ax_bars.spines[["top", "right"]].set_visible(False)
    ax_bars.tick_params(axis="y", labelsize=9)

    name, probability, _ = ranking[0]
    figure.suptitle(f"{model} zero-shot: {name} ({probability:.1%})", fontsize=12)
    return to_figure_image(figure)


# --------------------------------------------------------------------------- #
# Tool
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ZeroShotParams:
    repo: str
    classes_text: str
    template_text: str
    classes: tuple[ClassPrompts, ...]
    templates: tuple[str, ...]


def build_params(repo: str, classes_text: str, template_text: str) -> ZeroShotParams:
    """Validated parameters; ``ValueError`` says what to fix."""
    templates = parse_templates(template_text)
    classes = parse_classes(classes_text, templates)
    return ZeroShotParams(repo, classes_text, template_text, tuple(classes), templates)


def result_details(
    params: ZeroShotParams, result: ZeroShotResult, *, model: str, device: str
) -> dict[str, object]:
    details: dict[str, object] = {"Operation": "CLIP zero-shot classification", "Model": f"{model} ({params.repo})"}
    details["Device"] = device
    details["Prompts"] = prompt_summary(list(params.classes), params.templates)
    for rank, (name, probability, cosine) in enumerate(result.ranking(), start=1):
        details[f"{rank}. {name}"] = f"{probability:.1%} (cosine {cosine:.3f})"
    for item in params.classes:
        details[f"Sentences: {item.label}"] = " | ".join(item.prompts)
    details["Temperature"] = f"logits = {result.logit_scale:.0f} × cosine similarity, then softmax"
    details["Note"] = (
        f"The probabilities are shared among these {len(params.classes)} classes and always sum to 100%, "
        "even when none fits the image; the cosine similarity of each class does not depend on the others."
    )
    return details


class ClipZeroShotTool(ForensicsTool):
    tool_id = "clip_zero_shot"
    produces_figure = True
    title = "CLIP zero-shot"
    category = "Foundation models"
    description = (
        "Classify the image into any classes you type, each with any text, using CLIP; "
        "no training (Set 10.1)."
    )

    def __init__(self) -> None:
        template, classes = PRESETS[DEFAULT_PRESET]
        self._last = (MODELS[DEFAULT_MODEL], classes, template)

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if not clip_available():
            messagebox.showinfo(self.title, INSTALL_HINT, parent=parent)
            return None
        params = self._ask_params(parent)
        if params is None:
            return None
        image = document.current
        assert image is not None
        device = best_device()
        try:
            clip = self._load(parent, params.repo, device)
            result, seen = clip.classify(image, list(params.classes))
        except (OSError, ValueError, RuntimeError) as error:
            message = (
                f"Could not run CLIP ({params.repo}).\n\n{error}\n\n"
                "The first use downloads the model from the Hugging Face Hub, so it needs internet."
            )
            if parent is None:
                raise
            messagebox.showinfo(self.title, message, parent=parent)
            return None
        model = short_model_name(params.repo)
        summary = prompt_summary(list(params.classes), params.templates)
        (name, probability, cosine), (second, p2, _) = result.ranking()[:2]
        return ToolResult(
            image=render_zero_shot(image, seen, result, summary=summary, model=model),
            message=f"{model}: {name} ({probability:.1%}, cosine {cosine:.3f}) among "
            f"{len(params.classes)} classes; next {second} ({p2:.1%}).",
            details=result_details(params, result, model=model, device=device),
        )

    @staticmethod
    def _load(parent: tk.Misc | None, repo: str, device: str) -> ClipModel:
        if is_loaded(repo, device) or parent is None:
            return load_cached(repo, device)
        name = short_model_name(repo)
        window = ProgressWindow(parent, title="Loading CLIP…", total=1)
        try:
            window.note(
                f"Loading {name} on {device}…" if model_cached(repo)
                else f"Downloading {name} from the Hugging Face Hub (first use only)…"
            )
            return load_cached(repo, device)
        finally:
            window.close()

    def _ask_params(self, parent: tk.Misc | None) -> ZeroShotParams | None:
        last_repo, last_classes, last_template = self._last
        dialog: ParamDialog[ZeroShotParams] = ParamDialog(
            parent,
            title=self.title,
            intro="CLIP scores the image against a sentence for each class; the classes are "
            "whatever you type. No training: change the text, change the classifier.",
            action="Classify",
        )

        model_frame = dialog.section("Model")
        labels = {repo: label for label, repo in MODELS.items()}
        model_var = tk.StringVar(value=labels.get(last_repo, DEFAULT_MODEL))
        ttk.Combobox(
            model_frame, textvariable=model_var, values=list(MODELS), state="readonly", width=34
        ).grid(row=0, column=0, sticky="w")
        cache_note = ttk.Label(model_frame, style="Hint.TLabel")
        cache_note.grid(row=1, column=0, sticky="w", pady=(2, 0))

        class_frame = dialog.section("Classes")
        ttk.Label(class_frame, text="Example").grid(row=0, column=0, sticky="w")
        preset_var = tk.StringVar(value="")
        preset_box = ttk.Combobox(
            class_frame, textvariable=preset_var, values=list(PRESETS), state="readonly", width=26
        )
        preset_box.grid(row=0, column=1, sticky="w", padx=(10, 0))
        text = tk.Text(class_frame, width=48, height=8, wrap="none", undo=True, font=("TkFixedFont", 11))
        text.grid(row=1, column=0, columnspan=2, sticky="we", pady=(8, 0))
        text.insert("1.0", last_classes)
        text.edit_modified(False)
        ttk.Label(
            class_frame,
            style="Hint.TLabel",
            justify="left",
            text="One class per line.  cat  → the template's sentence.\n"
            "cat: a blurry photo of my cat  → your own sentence.\n"
            "Separate several sentences with |  to average them.",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        template_frame = dialog.section("Template (for lines without a colon)")
        template_var = tk.StringVar(value=last_template)
        ttk.Entry(template_frame, textvariable=template_var, width=50).grid(row=0, column=0, sticky="we")
        ttk.Label(
            template_frame, style="Hint.TLabel", text="{} is replaced by the class name; | separates templates."
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        def on_model(*_args: object) -> None:
            repo = MODELS[model_var.get()]
            cache_note.configure(
                text="In the local cache." if model_cached(repo)
                else "Not downloaded yet: the first run downloads it from Hugging Face."
            )
            dialog.refresh()

        def on_preset(_event: object = None) -> None:
            template, classes = PRESETS[preset_var.get()]
            text.delete("1.0", "end")
            text.insert("1.0", classes)
            template_var.set(template)
            dialog.refresh()

        def on_text_change(_event: object = None) -> None:
            if text.edit_modified():
                text.edit_modified(False)
                dialog.refresh()

        def new_line(_event: object) -> str:
            text.insert("insert", "\n")  # Return inserts a line here instead of pressing Classify
            text.see("insert")
            return "break"

        model_var.trace_add("write", on_model)
        template_var.trace_add("write", lambda *_args: dialog.refresh())
        preset_box.bind("<<ComboboxSelected>>", on_preset)
        text.bind("<<Modified>>", on_text_change)
        text.bind("<Return>", new_line)
        text.bind("<KP_Enter>", new_line)
        on_model()

        def validate() -> tuple[ZeroShotParams, str]:
            repo = MODELS[model_var.get()]
            params = build_params(repo, text.get("1.0", "end-1c"), template_var.get())
            sentences = sum(len(c.prompts) for c in params.classes)
            readout = (
                f"{len(params.classes)} classes · {sentences} sentences · "
                f"{short_model_name(repo)} · Ctrl/⌘+Return to classify"
            )
            return params, readout

        def accept_shortcut(_event: object) -> str:
            dialog._accept()
            return "break"

        for sequence in ("<Control-Return>", "<Command-Return>"):
            try:
                text.bind(sequence, accept_shortcut)
            except tk.TclError:
                pass  # <Command-…> exists only on macOS
        text.after_idle(text.focus_set)

        params = dialog.show(validate)
        if params is not None:
            self._last = (params.repo, params.classes_text, params.template_text)
        return params
