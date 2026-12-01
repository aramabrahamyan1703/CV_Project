"""Tests for Set 10.1: CLIP zero-shot classification with any classes and text.

Parsing and scoring tests need no PyTorch: the scores are computed from
embeddings with NumPy. The tool test swaps in a fake model, so nothing is
downloaded; the one test of the real CLIP runs only if ViT-B/32 is already in
the Hugging Face cache, and checks the course slide's numbers.
"""

import unittest

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import clip_zero_shot as cz


def _classes(text: str, template: str = cz.DEFAULT_TEMPLATE):
    return cz.parse_classes(text, cz.parse_templates(template))


class ParsingTests(unittest.TestCase):
    def test_plain_lines_use_the_template(self) -> None:
        classes = _classes("cat\n\n  dog  \n# a comment\nhot chocolate")
        self.assertEqual([c.label for c in classes], ["cat", "dog", "hot chocolate"])
        self.assertEqual(classes[2].prompts, ("a photo of a hot chocolate.",))
        self.assertFalse(any(c.own for c in classes))

    def test_a_colon_gives_the_class_its_own_sentences(self) -> None:
        classes = _classes("real: a real photo | an unedited {} picture\nfake: an AI-generated image")
        self.assertEqual(classes[0].prompts, ("a real photo", "an unedited real picture"))
        self.assertEqual(classes[1].prompts, ("an AI-generated image",))
        self.assertTrue(all(c.own for c in classes))

    def test_several_templates_are_all_applied(self) -> None:
        classes = _classes("cat\ndog", "a photo of a {}. | a sketch of a {}.")
        self.assertEqual(classes[1].prompts, ("a photo of a dog.", "a sketch of a dog."))

    def test_other_braces_in_a_template_are_kept(self) -> None:
        (cat, _) = _classes("cat\ndog", "a {} in {braces}")
        self.assertEqual(cat.prompts, ("a cat in {braces}",))

    def test_mistakes_are_explained(self) -> None:
        cases = {
            "cat": "at least two",
            "cat\nCat": "listed twice",
            ": a sentence\ndog": "no class name",
            "cat:\ndog": "write a sentence",
        }
        for text, expected in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, expected):
                _classes(text)
        with self.assertRaisesRegex(ValueError, r"needs \{\}"):
            cz.parse_templates("a photo of a cat")
        with self.assertRaisesRegex(ValueError, "Write a template"):
            cz.parse_templates("  |  ")
        with self.assertRaisesRegex(ValueError, "At most"):
            _classes("\n".join(f"class {i}" for i in range(cz.MAX_CLASSES + 1)))

    def test_every_preset_is_valid(self) -> None:
        for name, (template, text) in cz.PRESETS.items():
            with self.subTest(preset=name):
                params = cz.build_params(cz.MODELS[cz.DEFAULT_MODEL], text, template)
                self.assertGreaterEqual(len(params.classes), 2)

    def test_prompt_summary(self) -> None:
        templates = cz.parse_templates("a photo of {}.")
        self.assertEqual(cz.prompt_summary(_classes("a\nb", "a photo of {}."), templates),
                         'template: "a photo of {}."')
        mixed = cz.parse_classes("a\nb: own words", templates)
        self.assertEqual(cz.prompt_summary(mixed, templates), 'template: "a photo of {}." + own sentences')
        own = cz.parse_classes("a: x\nb: y", templates)
        self.assertEqual(cz.prompt_summary(own, templates), "own sentences")
        two = cz.parse_templates("{} | a {}")
        self.assertEqual(cz.prompt_summary(cz.parse_classes("a\nb", two), two), "2 templates averaged")


class ScoreTests(unittest.TestCase):
    def test_softmax_of_scaled_cosine(self) -> None:
        classes = _classes("x\ny\nz")
        image = np.array([1.0, 0.0, 0.0])
        prompts = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]])  # unnormalised on purpose
        result = cz.zero_shot_scores(image, prompts, classes, 100.0)
        np.testing.assert_allclose(result.similarities, [1.0, 0.0, 1 / np.sqrt(2)])
        logits = 100.0 * result.similarities
        expected = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
        np.testing.assert_allclose(result.probabilities, expected)
        self.assertAlmostEqual(result.probabilities.sum(), 1.0)
        self.assertEqual([name for name, _, _ in result.ranking()], ["x", "z", "y"])

    def test_temperature_sharpens(self) -> None:
        classes = _classes("x\ny")
        image, prompts = np.array([1.0, 0.2]), np.array([[1.0, 0.0], [0.0, 1.0]])
        soft = cz.zero_shot_scores(image, prompts, classes, 1.0).probabilities
        sharp = cz.zero_shot_scores(image, prompts, classes, 100.0).probabilities
        self.assertGreater(sharp[0], soft[0])
        self.assertGreater(sharp[0], 0.99)

    def test_a_class_embedding_averages_its_sentences(self) -> None:
        classes = cz.parse_classes("x: a | b\ny: c", ("{}",))
        prompts = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        result = cz.zero_shot_scores(np.array([1.0, 1.0]), prompts, classes, 100.0)
        # mean of (1,0) and (0,1), renormalised, points exactly at the image
        self.assertAlmostEqual(result.similarities[0], 1.0)
        self.assertAlmostEqual(result.similarities[1], -1 / np.sqrt(2))

    def test_wrong_number_of_embeddings_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 2"):
            cz.zero_shot_scores(np.ones(3), np.ones((3, 3)), _classes("x\ny"), 100.0)


class _FakeClip:
    """Embeds texts by which colour word they mention; the image by its mean colour."""

    repo = cz.MODELS[cz.DEFAULT_MODEL]
    logit_scale = 100.0
    words = ("red", "green", "blue")

    def classify(self, image, classes):
        colour = np.asarray(image.convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(axis=0)
        sentences = [p for c in classes for p in c.prompts]
        rows = np.array([[float(w in s) for w in self.words] for s in sentences]) + 1e-3
        seen = np.zeros((224, 224, 3), np.uint8)
        return cz.zero_shot_scores(colour, rows, classes, self.logit_scale), seen


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = dict(cz._loaded)
        self._device = cz.best_device
        cz.best_device = lambda: "cpu"
        cz._loaded.clear()
        cz._loaded.update(key=f"{_FakeClip.repo}|cpu", value=_FakeClip())

    def tearDown(self) -> None:
        cz._loaded.clear()
        cz._loaded.update(self._saved)
        cz.best_device = self._device

    @unittest.skipUnless(cz.clip_available(), "needs torch and transformers")
    def test_run_classifies_with_the_typed_classes(self) -> None:
        tool = cz.ClipZeroShotTool()
        document = ImageDocument()
        document.current = Image.new("RGB", (300, 200), (20, 30, 220))
        tool._ask_params = lambda _parent: None
        self.assertIsNone(tool.run(None, document))
        tool._ask_params = lambda _parent: cz.build_params(
            _FakeClip.repo, "warm: something red\nsky: a blue sky | the colour blue\ngreen", "a {}"
        )
        outcome = tool.run(None, document)
        self.assertIn("sky", outcome.message)
        self.assertTrue(outcome.details["1. sky"].endswith(")"))
        self.assertEqual(outcome.details["Sentences: sky"], "a blue sky | the colour blue")
        self.assertEqual(outcome.details["Prompts"], 'template: "a {}" + own sentences')
        self.assertEqual(outcome.image.mode, "RGB")

    def test_render_handles_many_classes(self) -> None:
        classes = _classes("\n".join(f"class {i}" for i in range(45)))
        rng = np.random.default_rng(0)
        result = cz.zero_shot_scores(rng.normal(size=8), rng.normal(size=(45, 8)), classes, 100.0)
        figure = cz.render_zero_shot(Image.new("RGB", (64, 48)), None, result, summary="test", model="CLIP")
        self.assertEqual(figure.mode, "RGB")
        self.assertGreater(figure.height, 400)


@unittest.skipUnless(
    cz.clip_available() and cz.model_cached("openai/clip-vit-base-patch32"),
    "CLIP ViT-B/32 not in the Hugging Face cache",
)
class RealClipTests(unittest.TestCase):
    def test_the_slide_coffee_example(self) -> None:
        from skimage import data

        clip = cz.ClipModel("openai/clip-vit-base-patch32", "cpu")
        template, text = cz.PRESETS["Drinks"]
        params = cz.build_params(clip.repo, text, template)
        result, seen = clip.classify(Image.fromarray(data.coffee()), list(params.classes))
        ranking = result.ranking()
        self.assertEqual(ranking[0][0], "coffee")
        self.assertAlmostEqual(ranking[0][1], 0.93, delta=0.02)  # slide 10.1: 0.93
        self.assertEqual(ranking[1][0], "tea")
        self.assertEqual(seen.shape, (224, 224, 3))
        self.assertAlmostEqual(result.logit_scale, 100.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
