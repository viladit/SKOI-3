"""Crop mechanics only. All pixel patterns and exports live in a temporary directory."""

import base64
import csv
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from collector_server import CLASSES, Collection


def fixture(number=1, label="I", corner=None):
    image = Image.new("RGB", (28, 24), (12, 34, 56))
    image.putpixel((5, 7), (number, 220, 0))
    if corner:
        image.putpixel((0, 0), corner)
    out = io.BytesIO()
    image.save(out, "PNG")
    return {"label": label, "session": "session-01", "source": "тест механики, временные данные",
            "box": [2, 3, 14, 10], "image": base64.b64encode(out.getvalue()).decode("ascii")}


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.folder = Path(self.scratch.name) / "test"
        self.store = Collection(self.folder)

    def test_crop_manifest_and_reopen(self):
        name = self.store.save(fixture())
        with Image.open(self.folder / name) as im:
            self.assertEqual(im.size, (12, 7))
            self.assertEqual(im.getpixel((3, 4)), (1, 220, 0))
            self.assertFalse(im.getexif())
        with (self.folder / "labels.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows, [{"filename": name, "label": "I", "session": "session-01",
                                 "source": "тест механики, временные данные"}])
        reopened = Collection(self.folder)
        self.assertEqual(reopened.status()["counts"]["I"], 1)
        self.assertEqual({p.name for p in self.folder.iterdir()}, {"labels.csv", name})

    def test_duplicate_frame_and_duplicate_crop(self):
        self.store.save(fixture())
        changed_box = fixture()
        changed_box["box"] = [1, 4, 15, 10]
        with self.assertRaisesRegex(ValueError, "скриншот"):
            self.store.save(changed_box)
        with self.assertRaisesRegex(ValueError, "фрагмент"):
            self.store.save(fixture(corner=(102, 102, 102)))
        self.assertEqual(self.store.status()["total"], 1)

    def test_reject_invalid_input_without_mutation(self):
        for change in ({"source": ""}, {"label": "Q"}, {"image": "not-a-png"},
                       {"box": [-1, 0, 14, 10]}, {"box": [1, 2, 14, 27]},
                       {"box": [0, 0, 2, 2]}, {"box": [15, 3, 25, 9]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.store.save(fixture() | change)
        self.assertEqual(self.store.status()["total"], 0)

    def test_jpeg_orientation_uses_visible_coordinates(self):
        original = Image.new("RGB", (30, 12), "white")
        for x in range(5):
            for y in range(4):
                original.putpixel((x, y), (0, 0, 0))
        out = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        original.save(out, "JPEG", exif=exif, quality=95)
        sample = fixture() | {"image": base64.b64encode(out.getvalue()).decode(),
                              "box": [5, 0, 12, 8]}
        name = self.store.save(sample)
        with Image.open(self.folder / name) as patch:
            self.assertEqual(patch.size, (7, 8))
            self.assertLess(patch.getpixel((6, 0))[0], 50)
            self.assertGreater(patch.getpixel((0, 7))[0], 200)

    def test_preserves_edited_crop_and_recovers_incomplete_export(self):
        name = self.store.save(fixture())
        raw = (self.folder / name).read_bytes()
        (self.folder / name).unlink()
        (self.folder / "labels.csv").unlink()
        Collection(self.folder)
        self.assertEqual((self.folder / name).read_bytes(), raw)
        (self.folder / name).write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "изменён"):
            self.store.save(fixture(2))
        self.assertEqual((self.folder / name).read_bytes(), b"edited")
        self.assertEqual(self.store.status()["total"], 1)

    def test_concurrent_posts_do_not_lose_data(self):
        with ThreadPoolExecutor(3) as pool:
            names = list(pool.map(lambda n: self.store.save(fixture(n)), range(1, 9)))
        self.assertEqual(len(set(names)), 8)
        with (self.folder / "labels.csv").open(newline="") as f:
            self.assertEqual({r["filename"] for r in csv.DictReader(f)}, set(names))

    def test_readiness_needs_all_classes_and_fifty(self):
        i = 0
        for label in CLASSES[:-1]:
            for _ in range(7):
                i += 1
                self.store.save(fixture(i, label))
        for i in range(43, 51):
            self.store.save(fixture(i, "I"))
        self.assertFalse(self.store.status()["ready"])
        for i in range(51, 58):
            self.store.save(fixture(i, CLASSES[-1]))
        self.assertTrue(self.store.status()["ready"])


if __name__ == "__main__":
    unittest.main()
