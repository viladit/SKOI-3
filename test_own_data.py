"""Изображения для этих технических тестов живут только во временном каталоге."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from own_data import audit_own_data


class OwnDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [
            ["one.png", "alpha", "round 1", "test fixture"],
            ["two.jpg", "beta", "round 1", "test fixture"],
        ]
        for row, x in zip(self.rows, (20, 80)):
            img = Image.new("L", (128, 128), "white")
            ImageDraw.Draw(img).line((x, 8, x + 25, 112), fill=0, width=9)
            img.save(self.root / row[0])
        self.manifest()

    def manifest(self):
        with (self.root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("filename", "label", "session", "source"))
            writer.writerows(self.rows)

    def audit(self, minimum=1):
        return audit_own_data(self.root, ("alpha", "beta"), min_per_class=minimum)

    def test_returns_all_metadata_in_manifest_order(self):
        self.rows.reverse()
        self.manifest()
        samples = self.audit()
        self.assertEqual([[s.filename, s.label, s.session, s.source] for s in samples], self.rows)
        self.assertEqual(samples[0].path, self.root.resolve() / "two.jpg")

    def test_minimum_applies_per_class(self):
        with self.assertRaisesRegex(ValueError, "собрано 1"):
            self.audit(minimum=2)

    def test_total_minimum_rejects_49_and_accepts_50(self):
        labels = tuple("IJLOSTZ")
        self.rows[0][1], self.rows[1][1] = labels[:2]
        for i in range(2, 49):
            name = f"sample-{i}.png"
            img = Image.new("L", (64, 32), "white")
            img.putpixel((i, 8), 0)
            img.save(self.root / name)
            self.rows.append([name, labels[i % 7], "round", "test fixture"])
        self.manifest()
        with self.assertRaisesRegex(ValueError, "49.*50"):
            audit_own_data(self.root, labels, min_per_class=7, min_total=50)
        img = Image.new("L", (64, 32), "white")
        img.putpixel((49, 8), 0)
        img.save(self.root / "sample-49.png")
        self.rows.append(["sample-49.png", labels[0], "round", "test fixture"])
        self.manifest()
        self.assertEqual(len(audit_own_data(self.root, labels, 7, min_total=50)), 50)

    def test_rejects_unlisted_image_and_missing_listed_image(self):
        (self.root / "two.jpg").rename(self.root / "third.jpg")
        with self.assertRaisesRegex(ValueError, "Отсутствуют .*two.jpg.*лишние .*third.jpg"):
            self.audit()

    def test_invalid_metadata(self):
        for column, value, reason in (
            (0, "../one.png", "Недопустимое имя"), (0, r"a\b.png", "Недопустимое имя"),
            (0, "two.jpg", "Повтор имени"), (1, "other", "неизвестная метка"),
            (2, "", "четыре непустых поля"), (3, " ", "четыре непустых поля"),
        ):
            with self.subTest(column=column, value=value):
                previous = self.rows[0][column]
                self.rows[0][column] = value
                self.manifest()
                with self.assertRaisesRegex(ValueError, reason):
                    self.audit()
                self.rows[0][column] = previous

    def test_bad_file_or_unsupported_format(self):
        path = self.root / "two.jpg"
        for suffix in ("broken", "wrong format", "truncated"):
            with self.subTest(suffix=suffix):
                if suffix == "broken":
                    path.write_bytes(b"not an image")
                elif suffix == "wrong format":
                    Image.new("L", (128, 128)).save(path, format="PNG")
                else:
                    Image.new("L", (128, 128)).save(path)
                    path.write_bytes(path.read_bytes()[:-8])
                with self.assertRaisesRegex(ValueError, "two.jpg"):
                    self.audit()

    def test_blank_and_transparent_images(self):
        for blank in (Image.new("RGB", (32, 32), "black"), Image.new("RGBA", (32, 32))):
            with self.subTest(mode=blank.mode):
                blank.save(self.root / "one.png")
                with self.assertRaisesRegex(ValueError, "Однотонное"):
                    self.audit()

    def test_reencoded_pixels_after_exif_orientation(self):
        (self.root / "two.jpg").unlink()
        self.rows[1][0] = "copy.png"
        with Image.open(self.root / "one.png") as img:
            rotated = img.convert("RGB").transpose(Image.Transpose.ROTATE_90)
            exif = Image.Exif()
            exif[274] = 6
            rotated.save(self.root / "copy.png", exif=exif, compress_level=1)
        self.manifest()
        with self.assertRaisesRegex(ValueError, "Копия изображения"):
            self.audit()

    def test_jpeg_resave_of_png(self):
        with Image.open(self.root / "one.png") as img:
            img.convert("RGB").save(self.root / "two.jpg", quality=80)
        with self.assertRaisesRegex(ValueError, "JPEG-копия"):
            self.audit()

    def test_symlink_is_invalid(self):
        path = self.root / "two.jpg"
        path.unlink()
        path.symlink_to(self.root / "one.png")
        with self.assertRaisesRegex(ValueError, "обычный файл"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
