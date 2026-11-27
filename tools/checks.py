"""Проверки лабораторной. Из каталога lab3: python -m unittest -v tools.checks."""

import base64
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from figures import LABELS, binary_label, make_data, prepare_image
from lab import fingerprint, load_test, validate_count
from tools.collect import Collection


class LabChecks(unittest.TestCase):
    def test_train_and_val_are_distinct_and_reproducible(self):
        split = make_data()
        for original, repeat in zip(split, make_data(), strict=True):
            np.testing.assert_array_equal(original, repeat)
        train_x, train_y, val_x, val_y = split
        self.assertEqual(train_x.shape, (40, 32, 32))
        self.assertEqual(val_x.shape, (10, 32, 32))
        self.assertEqual(np.bincount(train_y).tolist(), [20, 20])
        self.assertEqual(np.bincount(val_y).tolist(), [4, 6])
        self.assertEqual(len({im.tobytes() for im in np.concatenate((train_x, val_x))}), 50)

    def test_old_and_new_labels(self):
        self.assertEqual(LABELS, ("square", "other"))
        self.assertEqual(binary_label("O"), "square")
        self.assertTrue(all(binary_label(label) == "other" for label in "IJLSTZ"))
        self.assertEqual(tuple(map(binary_label, LABELS)), LABELS)
        with self.assertRaises(ValueError):
            binary_label("Q")

    def test_independent_test_count(self):
        with self.assertRaises(ValueError):
            validate_count(["square"] + ["other"] * 48)
        with self.assertRaises(ValueError):
            validate_count(["other"] * 50)
        validate_count(["square"] + ["other"] * 49)
        validate_count(["square"] * 40 + ["other"] * 11)

    def test_duplicate_frame_cannot_be_counted_again(self):
        # One geometric fixture exercises the collector; it is never evaluated by the CNN.
        image = Image.new("RGB", (20, 20), "black")
        ImageDraw.Draw(image).rectangle((7, 7, 12, 12), fill="white")
        output = io.BytesIO()
        image.save(output, "PNG")
        sample = {"label": "square", "session": "unit-test", "source": "temporary fixture",
                  "box": [1, 1, 19, 19], "image": base64.b64encode(output.getvalue()).decode("ascii")}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "collection"
            collector = Collection(folder)
            name = collector.save(sample)
            with self.assertRaises(ValueError):
                collector.save(sample | {"box": [0, 0, 20, 20], "label": "other"})
            reopened = Collection(folder)
            self.assertEqual(reopened.status()["counts"], {"square": 1, "other": 0})
            with (folder / "labels.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [
                    {"filename": name, "label": "square", "session": "unit-test", "source": "temporary fixture"}
                ])
            with Image.open(folder / name) as crop:
                pixels = prepare_image(crop)
                self.assertEqual(pixels.shape, (32, 32))
            # Matching a canonical silhouette does not make a new original a copy.
            with patch("lab.validate_count"):
                rows, _, _ = load_test(folder, {fingerprint(pixels)})
                self.assertTrue(rows[0]["matches_development_input"])
            with self.assertRaises(ValueError):
                load_test(folder, set())


if __name__ == "__main__":
    unittest.main()
