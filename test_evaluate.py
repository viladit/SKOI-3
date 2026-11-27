"""Technical fixtures for the evaluation path. No student test images are included."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

import evaluate
import tetris_data
from network import TetrisCNN
from own_data import audit_own_data


class EvaluationTests(unittest.TestCase):
    def test_example_selection(self):
        logits = torch.tensor([[2., 0.], [0., 4.], [1., 0.]])
        self.assertEqual(evaluate.choose_example(logits, torch.tensor([1, 0, 0])),
                         (1, "largest_margin_error"))
        self.assertEqual(evaluate.choose_example(logits, torch.tensor([0, 1, 0])),
                         (2, "smallest_margin_correct"))

    def test_reload_audit_and_output_on_tiny_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "fixtures"
            data.mkdir()
            with (data / "labels.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["filename", "label", "session", "source"])
                for i, label in enumerate(tetris_data.CLASSES):
                    image = Image.new("RGB", (100, 60), "black")
                    ImageDraw.Draw(image).rectangle((10, 10, 15 + i * 8, 40), fill="white")
                    image.save(data / f"{i}.png")
                    writer.writerow([f"{i}.png", label, "unit-test", "technical fixture"])
            fp = root / "development_fingerprints.txt"
            fp.write_text("")
            model_path = root / "model.pt"
            frozen = {"state_dict": TetrisCNN().state_dict(), "classes": list(tetris_data.CLASSES),
                      "preprocess_sha256": evaluate.digest(Path(tetris_data.__file__)),
                      "development_sha256": evaluate.digest(fp)}
            torch.save(frozen, model_path)
            with self.assertRaises(ValueError):
                evaluate.evaluate(data, model_path, root / "incomplete")
            self.assertFalse((root / "incomplete").exists())

            samples = audit_own_data(data, tetris_data.CLASSES, min_per_class=1)
            # The production minimum was tested above. Use only seven fixtures here.
            with patch.object(evaluate, "audit_own_data", return_value=samples):
                summary = evaluate.evaluate(data, model_path, root / "run")
                repeat = evaluate.evaluate(data, model_path, root / "repeat")
            self.assertEqual(summary, repeat)
            matrix = summary["confusion_matrix"]
            self.assertEqual(sum(map(sum, matrix)), 7)
            self.assertEqual(sum(row[i] for i, row in enumerate(matrix)), summary["correct"])
            self.assertEqual(json.loads((root / "run/metrics.json").read_text()), summary)
            pred_file = root / "run/predictions.csv"
            self.assertEqual(pred_file.read_bytes(), (root / "repeat/predictions.csv").read_bytes())
            with pred_file.open() as file:
                first = next(csv.DictReader(file))
            with self.assertRaisesRegex(ValueError, "совпадает"):
                evaluate.prepare_test(samples, {first["input_sha256"]})
            for name in ("example.png", "confusion.png"):
                with Image.open(root / "run" / name) as fig:
                    fig.verify()


if __name__ == "__main__":
    unittest.main()
