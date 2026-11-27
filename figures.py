"""Данные для CNN: квадрат O или любое другое тетромино."""

import numpy as np
from PIL import Image, ImageDraw, ImageOps

LABELS = ("square", "other")
SHAPES = {
    "O": ("11", "11"), "I": ("1111",), "J": ("100", "111"),
    "L": ("001", "111"), "S": ("011", "110"), "T": ("010", "111"),
    "Z": ("110", "011"),
}


def binary_label(label: str) -> str:
    if label in LABELS:
        return label
    if label not in SHAPES:
        raise ValueError(f"Неизвестная метка тетромино: {label!r}")
    return "square" if label == "O" else "other"


def prepare_image(image: Image.Image) -> np.ndarray:
    """Превратить фрагмент с одной фигурой и свободным краем в 32×32."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    raw = np.asarray(image, dtype=np.int16)
    rgb, alpha = raw[:, :, :3], raw[:, :, 3]
    # Если вокруг фигуры прозрачность, силуэт задаёт альфа-канал.
    if np.median(np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]))) < 32:
        contrast = alpha
    else:
        edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        contrast = np.abs(rgb - np.median(edge, axis=0)).max(axis=2) * (alpha / 255)
    peak = float(np.percentile(contrast, 99))
    if peak < 10:
        raise ValueError("На фрагменте не видна контрастная фигура")
    gray = np.clip(contrast * (255.0 / peak), 0, 255)
    gray[gray < 40] = 0
    crop = Image.fromarray(gray.astype(np.uint8))
    crop = crop.crop(crop.getbbox())
    # Учитываем исходный масштаб, сохраняем пропорции и центрируем силуэт.
    size = round(22 + 6 * max(crop.width / image.width, crop.height / image.height))
    crop = ImageOps.contain(crop, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (32, 32))
    canvas.paste(crop, ((32 - crop.width) // 2, (32 - crop.height) // 2))
    return np.asarray(canvas)


def _draw(name, style, rng):
    matrix = np.array([list(row) for row in SHAPES[name]]) == "1"
    matrix = np.rot90(matrix, int(rng.integers(4)))
    cell = int(rng.integers(13, 26))
    gap = int(rng.integers(0, 4))
    margin = int(rng.integers(4, 20))
    background = rng.integers(4, 57, size=3)
    color = rng.integers(100, 250, size=3)
    if rng.integers(2):
        background, color = 255 - background, 255 - color
    shade = tuple(((background + color) // 2).tolist())
    width, height = matrix.shape[1] * cell, matrix.shape[0] * cell
    image = Image.new("RGB", (width + 2*margin, height + 2*margin), tuple(background.tolist()))
    draw = ImageDraw.Draw(image)
    for row, col in np.argwhere(matrix).tolist():
        x, y = margin + col * cell, margin + row * cell
        right, bottom = x + cell - gap - 1, y + cell - gap - 1
        draw.rectangle((x, y, right, bottom), fill=tuple(color.tolist()))
        if style == "bevel":
            draw.line([(x, bottom), (right, bottom), (right, y)], fill=shade, width=2)
        elif style == "frame":
            draw.rectangle((x, y, right, bottom), outline=shade, width=2)
    return prepare_image(image)


def make_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Вернуть train_x, train_y, val_x, val_y. Собственный test читается отдельно."""
    rng = np.random.default_rng(42)
    seen = set()

    def split(groups):
        pixels, targets = [], []
        for style, shapes in groups:
            for name in shapes:
                for _ in range(200):
                    sample = _draw(name, style, rng)
                    key = sample.tobytes()
                    if key not in seen:
                        break
                else:
                    raise RuntimeError(f"Не удалось получить уникальную фигуру {name}")
                seen.add(key)
                pixels.append(sample)
                targets.append(LABELS.index(binary_label(name)))
        return np.stack(pixels), np.array(targets, dtype=np.int64)

    train = split([("flat", "O"*10 + "IJLSTZIJLS"), ("bevel", "O"*10 + "TZIJLSTZIJ")])
    val = split([("frame", "OOOOIJLSTZ")])
    return *train, *val
