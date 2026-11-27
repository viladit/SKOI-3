import unittest
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tetris_data import CLASSES, SHAPES, TRAIN_STYLES, VAL_STYLES, _geometry, build_splits, prepare_image


class TetrominoDataTests(unittest.TestCase):
    def test_four_connected_cells_and_seven_rotation_families(self):
        self.assertEqual(CLASSES, ("I", "J", "L", "O", "S", "T", "Z"))
        seen_rotations = set()
        for label, expected_orientations in zip(CLASSES, (2, 4, 4, 1, 2, 4, 2), strict=True):
            base = _geometry(label, 0)
            points = {tuple(point) for point in np.argwhere(base)}
            self.assertEqual(len(points), 4)
            # Все четыре занятые клетки соединены стороной.
            reached = {next(iter(points))}
            for _ in range(3):
                reached |= {p for p in points if any(abs(p[0]-r) + abs(p[1]-c) == 1 for r, c in reached)}
            self.assertEqual(reached, points)
            rotations = set()
            for turn in range(4):
                rotated = _geometry(label, turn)
                rotations.add((rotated.shape, rotated.tobytes()))
            self.assertEqual(len(rotations), expected_orientations)
            self.assertTrue(seen_rotations.isdisjoint(rotations))
            seen_rotations.update(rotations)
        self.assertEqual(SHAPES["J"], ("100", "111"))
        self.assertEqual(SHAPES["L"], ("001", "111"))
        self.assertEqual(SHAPES["S"], ("011", "110"))
        self.assertEqual(SHAPES["Z"], ("110", "011"))

    def test_single_tetromino_on_different_backgrounds(self):
        # Цельный T без швов; пропорции внешней рамки 3:2.
        image = Image.new("RGB", (96, 90), (19, 19, 19))
        draw = ImageDraw.Draw(image)
        for row, col in np.argwhere(_geometry("T", 0)):
            x, y = 12 + int(col) * 20, 16 + int(row) * 20
            draw.rectangle((x, y, x+19, y+19), fill=(237, 237, 237))
        dark = prepare_image(image)
        np.testing.assert_array_equal(dark, prepare_image(ImageOps.invert(image)))
        self.assertEqual(dark.dtype, np.uint8)
        ys, xs = np.where(dark > 128)
        self.assertAlmostEqual(np.ptp(xs) / np.ptp(ys), 1.5, delta=0.1)
        # Пустые поля должны остаться хотя бы по пикселю с каждой стороны.
        self.assertGreater(min(xs.min(), ys.min()), 0)
        self.assertLess(max(xs.max(), ys.max()), 31)
        alpha = image.convert("L").point(lambda v: 255 if v > 100 else 0)
        for color in ("white", "black"):
            transparent = Image.new("RGBA", image.size, color)
            transparent.putalpha(alpha)
            np.testing.assert_array_equal(dark, prepare_image(transparent))

    def test_exif_orientation_and_empty_frame(self):
        image = Image.new("RGB", (70, 60), "black")
        ImageDraw.Draw(image).polygon([(14, 12), (28, 12), (28, 36), (54, 36),
                                      (54, 49), (14, 49)], fill="white")
        tagged = image.copy()
        tagged.getexif()[274] = 6
        expected = image.transpose(Image.Transpose.ROTATE_270)
        np.testing.assert_array_equal(prepare_image(expected), prepare_image(tagged))
        with self.assertRaises(ValueError):
            prepare_image(Image.new("RGB", (64, 64), "white"))

    def test_split_membership_reproducibility_and_no_pixel_duplicates(self):
        train, val = build_splits()
        self.assertTrue(set(train.styles).isdisjoint(val.styles))
        self.assertTrue(set(train.ids).isdisjoint(val.ids))
        seen = set()
        for split, themes, count in ((train, TRAIN_STYLES, 64), (val, VAL_STYLES, 28)):
            self.assertEqual(split.targets.dtype, np.int64)
            self.assertEqual(split.pixels.dtype, np.uint8)
            self.assertEqual(split.pixels.shape, (7 * len(themes) * count, 32, 32))
            self.assertEqual(len(set(split.ids)), len(split.targets))
            self.assertEqual(
                Counter(zip(split.styles, split.targets, strict=True)),
                {(s, i): count for s in themes for i in range(7)}
            )
            for sample in split.pixels:
                self.assertNotIn(sample.tobytes(), seen)
                seen.add(sample.tobytes())
        for first, second in zip((train, val), build_splits(), strict=True):
            self.assertEqual(first.ids, second.ids)
            np.testing.assert_array_equal(first.pixels, second.pixels)
            np.testing.assert_array_equal(first.targets, second.targets)


if __name__ == "__main__":
    unittest.main()
