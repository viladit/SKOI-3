import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from network import TetrisCNN, fit, measure, to_tensors
from reporting import classification_summary
from tetris_data import CLASSES, build_splits
from train import run


class ExperimentTests(unittest.TestCase):
    def test_training_preserves_previous_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "model.pt"
            marker.write_bytes(b"saved model")
            with self.assertRaisesRegex(ValueError, "--out"):
                run(root)
            self.assertEqual(marker.read_bytes(), b"saved model")
    def test_data_reproducibility_and_separation(self):
        train, val = build_splits()
        again_train, again_val = build_splits()
        for split, again in ((train, again_train), (val, again_val)):
            self.assertEqual(split.ids, again.ids)
            np.testing.assert_array_equal(split.pixels, again.pixels)
            np.testing.assert_array_equal(split.targets, again.targets)
            self.assertEqual(len(set(split.ids)), len(split.targets))
            self.assertEqual(np.unique(split.targets).tolist(), list(range(len(CLASSES))))
            images, labels = to_tensors(split)
            self.assertEqual(images.shape, (len(labels), 1, 32, 32))
            np.testing.assert_array_equal((images[:, 0].numpy() * 255).round(), split.pixels)
        self.assertTrue(set(train.styles).isdisjoint(val.styles))
        self.assertTrue(set(train.ids).isdisjoint(val.ids))
        self.assertTrue(set(map(bytes, train.pixels)).isdisjoint(map(bytes, val.pixels)))

    def test_confusion_uses_true_class_for_rows(self):
        metrics = classification_summary([0, 0, 1, 1, 1], [0, 1, 0, 0, 1], ("a", "b"))
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [2, 1]])
        self.assertEqual(metrics["accuracy"], 2 / 5)

    def test_checkpoint_minimizes_validation_loss(self):
        generator = torch.Generator().manual_seed(10)
        images = torch.rand(8, 1, 32, 32, generator=generator)
        labels = torch.arange(8) % 7
        val_labels = (labels + 1) % 7
        model, selected, history = fit(images, labels, images, val_labels, epochs=4)
        best = min(history, key=lambda epoch: epoch["val_loss"])
        restored = TetrisCNN()
        restored.load_state_dict(model.state_dict())
        actual_loss, _, logits = measure(restored, images, val_labels)
        self.assertEqual(logits.shape, (len(labels), len(CLASSES)))
        self.assertEqual(selected, best["epoch"])
        self.assertEqual(actual_loss, best["val_loss"])


if __name__ == "__main__":
    unittest.main()
