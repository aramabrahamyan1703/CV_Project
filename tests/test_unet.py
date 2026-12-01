"""Tests for Set 11.1: tray data, the notebook's U-Net, Dice, training and the tools.

Data tests build a tiny TrayDataset-shaped folder, so they need neither the
real dataset nor PyTorch. Model tests need PyTorch, run on the CPU with small
synthetic images and are skipped without it.
"""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import unet_data as ud

HAVE_TORCH = importlib.util.find_spec("torch") is not None
NEEDS_TORCH = unittest.skipUnless(HAVE_TORCH, "needs torch (pip install -r requirements.txt)")

if HAVE_TORCH:
    import torch

    from forensics_app.tools import unet


def _scene(seed: int, size=(64, 96)):
    """A dark image with one bright 'food' square (class 20) on a 'tray' (class 1)."""
    rng = np.random.default_rng(seed)
    height, width = size
    classes = np.zeros(size, dtype=np.uint8)
    classes[8:-8, 8:-8] = 1
    top, left = rng.integers(10, height // 2), rng.integers(10, width // 2)
    classes[top : top + 16, left : left + 20] = 20
    image = rng.integers(0, 40, size=(*size, 3), dtype=np.uint8)
    image[classes == 1] = (150, 130, 90)
    image[classes == 20] = (230, 120, 30)
    return image, classes


def _make_dataset(root: Path, trays: int = 4, photos: int = 3, tests: int = 2) -> Path:
    """TrayDataset layout: XTrain/yTrain with <tray><nn>, XTest/yTest with <tray>; RGB masks."""
    for folder in ("XTrain", "yTrain", "XTest", "yTest"):
        (root / folder).mkdir(parents=True)
    seed = 0
    for tray in range(trays):
        for photo in range(1, photos + 1):
            image, classes = _scene(seed)
            seed += 1
            name = f"{tray + 1}001a{photo:02d}"
            Image.fromarray(image).save(root / "XTrain" / f"{name}.jpg", quality=95)
            Image.fromarray(np.dstack([classes] * 3)).save(root / "yTrain" / f"{name}.png")
    for test in range(tests):
        image, classes = _scene(100 + test)
        Image.fromarray(image).save(root / "XTest" / f"{test + 1}005a.JPG", quality=95)
        Image.fromarray(np.dstack([classes] * 3)).save(root / "yTest" / f"{test + 1}005a.png")
    return root


class DataTests(unittest.TestCase):
    def test_tray_ids_strip_the_photo_number_only(self) -> None:
        self.assertEqual(ud.tray_id("1001a01"), "1001a")
        self.assertEqual(ud.tray_id("7001a73"), "7001a")
        self.assertEqual(ud.tray_id("1005a"), "1005a")  # test photos have no number
        self.assertEqual(ud.tray_id("1234"), "1234")

    def test_the_notebooks_dice_example(self) -> None:
        P = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        G = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertAlmostEqual(ud.dice_score(P, G), 0.50, places=5)
        self.assertAlmostEqual(np.mean(P == G), 0.75)
        self.assertAlmostEqual(ud.iou_score(P, G), 2 / 6, places=5)
        d = ud.dice_score(P, G)
        self.assertAlmostEqual(ud.iou_score(P, G), d / (2 - d), places=5)
        self.assertAlmostEqual(ud.dice_score(np.zeros((2, 2)), np.zeros((2, 2))), 1.0)  # both empty

    def test_masks_resize_with_nearest_and_food_is_class_five_and_up(self) -> None:
        classes = np.array([[0, 1, 4, 5], [2, 3, 20, 42]], dtype=np.uint8).repeat(16, 0).repeat(16, 1)
        small = ud.resize_mask(classes, (7, 13))
        self.assertTrue(set(np.unique(small)) <= set(np.unique(classes)))  # no invented classes
        np.testing.assert_array_equal(ud.food_mask(np.array([0, 1, 2, 3, 4, 5, 20, 42])), [0, 0, 0, 0, 0, 1, 1, 1])

    def test_rgb_masks_must_have_identical_channels(self) -> None:
        with TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "good.png", Path(tmp) / "bad.png"
            Image.fromarray(np.dstack([np.full((4, 4), 7, np.uint8)] * 3)).save(good)
            Image.fromarray(np.dstack([np.full((4, 4), 7, np.uint8), np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)])).save(bad)
            self.assertTrue((ud.read_mask(good) == 7).all())
            with self.assertRaisesRegex(ValueError, "channels differ"):
                ud.read_mask(bad)

    def test_pairs_load_and_the_tray_split_never_shares_a_tray(self) -> None:
        with TemporaryDirectory() as tmp:
            root = _make_dataset(Path(tmp) / "TrayDataset")
            train, test = ud.dataset_pairs(Path(tmp))  # found one level down
            self.assertEqual((len(train), len(test)), (12, 2))
            self.assertEqual(test[0][0].suffix, ".JPG")  # upper-case extensions pair too
            data = ud.load_pairs(train, (32, 48))
            self.assertEqual((data.images.shape, data.masks.shape), ((12, 32, 48, 3), (12, 32, 48)))
            self.assertEqual(set(np.unique(data.masks)), {0, 1})
            train_idx, val_idx, held = ud.split_by_tray(data.names, 1, seed=42)
            self.assertEqual(len(held), 1)
            self.assertEqual(len(val_idx), 3)
            self.assertFalse({ud.tray_id(data.names[i]) for i in train_idx} & {ud.tray_id(data.names[i]) for i in val_idx})
            self.assertEqual(ud.split_by_tray(data.names, 1, seed=42)[2], held)  # seeded
            with self.assertRaises(ValueError):
                ud.split_by_tray(data.names, 4, seed=0)  # all trays: nothing left to train on
            self.assertEqual(ud.ground_truth_for(root / "XTest" / "1005a.JPG"), root / "yTest" / "1005a.png")
            self.assertIsNone(ud.ground_truth_for(Path(tmp) / "elsewhere.jpg"))

    def test_passport_round_trip_and_refusals(self) -> None:
        passport = ud.UNetPassport(base=16, input_size=(128, 208), threshold=0.5, history={"train_loss": [1.0], "val_dice": [0.5]},
                                   best_epoch=1, test={"dice_mean": 0.9, "dice_std": 0.05, "iou_mean": 0.82, "n": 8})
        with TemporaryDirectory() as tmp:
            path = ud.save_passport(passport, Path(tmp))
            self.assertEqual(ud.load_passport(path.with_name("model.pt")), passport)
            path.write_text('{"format": "forensics-cnn-passport/1"}')
            with self.assertRaisesRegex(ValueError, "not a U-Net passport"):
                ud.load_passport(Path(tmp))
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No passport.json"):
                ud.load_passport(Path(tmp))


@NEEDS_TORCH
class UNetTests(unittest.TestCase):
    def test_the_notebooks_architecture(self) -> None:
        model = unet.build_model(seed=0)
        self.assertEqual(unet.count_parameters(model), 482_737)
        self.assertEqual(tuple(model(torch.zeros(1, 3, 128, 208)).shape), (1, 1, 128, 208))

    def test_dice_coef_matches_numpy_and_the_loss_prefers_the_truth(self) -> None:
        P = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)[None, None]
        G = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)[None, None]
        self.assertAlmostEqual(float(unet.dice_coef(P, G)), 0.5, places=5)
        good = unet.loss_fn((G * 2 - 1) * 8, G)  # confident and right
        bad = unet.loss_fn((P * 2 - 1) * 8, G)  # confident and half wrong
        self.assertLess(float(good), float(bad))

    def _data(self):
        with TemporaryDirectory() as tmp:
            _make_dataset(Path(tmp), trays=4, photos=4)
            train_pairs, test_pairs = ud.dataset_pairs(Path(tmp))
            everything = ud.load_pairs(train_pairs, (32, 48))
            test = ud.load_pairs(test_pairs, (32, 48))
        train_idx, val_idx, _ = ud.split_by_tray(everything.names, 1, seed=0)
        return everything.subset(train_idx), everything.subset(val_idx), test

    def test_training_keeps_the_best_epoch_and_learns_the_squares(self) -> None:
        train, val, test = self._data()
        model = unet.build_model(base=8, seed=0)
        result = unet.train(model, train, val, unet.UNetTrainConfig(epochs=15, batch_size=4, learning_rate=3e-3, seed=0))
        self.assertEqual(result.epochs_done, 15)
        self.assertEqual(result.best_val_dice, max(result.history["val_dice"]))
        self.assertEqual(result.best_epoch, int(np.argmax(result.history["val_dice"])) + 1)
        kept = unet.evaluate(model, val)  # the model holds the best epoch's weights
        self.assertAlmostEqual(float(kept.mean()), result.best_val_dice, places=5)
        self.assertGreater(float(unet.evaluate(model, test).mean()), 0.8)  # 5% food: needs ~15 epochs

    def test_cancel_keeps_the_best_finished_epoch_or_restores_the_start(self) -> None:
        train, val, _ = self._data()
        config = unet.UNetTrainConfig(epochs=5, batch_size=4, seed=0)
        model = unet.build_model(base=8, seed=1)
        start = {k: v.clone() for k, v in model.state_dict().items()}
        with self.assertRaises(unet.TrainingCancelled):
            unet.train(model, train, val, config, cancelled=lambda: True)
        self.assertTrue(all(torch.equal(v, start[k]) for k, v in model.state_dict().items()))
        calls = iter(range(10_000))  # 3 training batches + 1 validation check per epoch: stop in epoch 3
        result = unet.train(model, train, val, config, cancelled=lambda: next(calls) >= 9)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.epochs_done, 2)
        self.assertAlmostEqual(float(unet.evaluate(model, val).mean()), result.best_val_dice, places=5)

    def test_saved_model_loads_with_identical_predictions_at_any_image_size(self) -> None:
        model = unet.build_model(base=8, seed=0)
        image, _ = _scene(5, size=(100, 150))
        before = unet.food_probability(model, image, (32, 48))
        self.assertEqual(before.shape, (100, 150))  # upsampled to the image's own size
        passport = ud.UNetPassport(base=8, input_size=(32, 48), threshold=0.5)
        with TemporaryDirectory() as tmp:
            unet.save_model(model, passport, Path(tmp))
            loaded, loaded_passport = unet.load_model(Path(tmp) / "model.pt")
            self.assertEqual(loaded_passport, passport)
            np.testing.assert_allclose(unet.food_probability(loaded, image, (32, 48)), before, rtol=1e-5, atol=1e-6)
            ud.save_passport(ud.UNetPassport(base=16, input_size=(32, 48), threshold=0.5), Path(tmp))
            with self.assertRaisesRegex(ValueError, "does not hold weights"):
                unet.load_model(Path(tmp))


@NEEDS_TORCH
class ToolTests(unittest.TestCase):
    def test_training_run_saves_a_model_that_segments_with_ground_truth(self) -> None:
        from forensics_app.tools import unet_tools as ut

        with TemporaryDirectory() as tmp:
            root = _make_dataset(Path(tmp) / "TrayDataset", trays=4, photos=4)
            request = ut.UNetTrainRequest(root, epochs=2, batch_size=4, tray_split=True, val_trays=1,
                                          device="cpu", output=Path(tmp) / "model")
            stages = []
            outcome = ut.run_training(request, lambda s, d, t: stages.append(s), lambda: False)
            passport = outcome.passport
            self.assertEqual(passport.dataset["val_samples"], 4)
            self.assertEqual(len(passport.dataset["val_trays"]), 1)
            self.assertEqual(passport.test["n"], 2)
            self.assertEqual(len(passport.history["val_dice"]), 2)
            self.assertIn("Reading training photos", stages)
            self.assertEqual(ut.UNetTrainingTool()._result(request, outcome).image.mode, "RGB")

            random_request = ut.UNetTrainRequest(root, 1, 4, False, 1, "cpu", Path(tmp) / "random")
            self.assertIn("random 15%", ut.run_training(random_request, lambda *a: None, lambda: False).passport.dataset["split"])
            self.assertIsNone(ut.run_training(random_request, lambda *a: None, lambda: True))  # cancelled while reading

            tool = ut.UNetSegmentationTool()
            document = ImageDocument()
            test_image = root / "XTest" / "1005a.JPG"
            document.load(test_image)
            seen = []
            tool._ask_params = lambda _parent, truth: seen.append(truth)  # cancelled dialog
            self.assertIsNone(tool.run(None, document))
            self.assertEqual(seen, [root / "yTest" / "1005a.png"])  # the mask was found by itself
            truth = seen[0]
            tool._ask_params = lambda _parent, _truth: ut.SegmentParams(outcome.folder / "model.pt", truth, 0.5, 0.45)
            result = tool.run(None, document)
        self.assertIn("Dice", result.details)
        self.assertEqual(result.image.mode, "RGB")

    def test_error_map_colours_each_kind_of_pixel(self) -> None:
        from forensics_app.tools import unet_tools as ut

        image = np.zeros((1, 4, 3), dtype=np.uint8)
        out = ut.error_map(image, np.array([[1, 1, 0, 0]]), np.array([[1, 0, 1, 0]]), alpha=1.0)
        self.assertEqual(tuple(out[0, 0]), ut.TP_COLOUR)
        self.assertEqual(tuple(out[0, 1]), ut.FP_COLOUR)
        self.assertEqual(tuple(out[0, 2]), ut.FN_COLOUR)
        self.assertEqual(tuple(out[0, 3]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
