"""Процедурные train/val. Личные игровые скриншоты проходят только prepare_image."""

import hashlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps


CLASSES = ("I", "J", "L", "O", "S", "T", "Z")
# Вид при появлении в обычной ориентации: строки сверху вниз, столбцы слева направо.
SHAPES = {
    "I": ("1111",),
    "J": ("100", "111"),
    "L": ("001", "111"),
    "O": ("11", "11"),
    "S": ("011", "110"),
    "T": ("010", "111"),
    "Z": ("110", "011"),
}
TRAIN_STYLES = ("flat", "bevel", "inset")
VAL_STYLES = ("frame", "stripe")
SEED = 42


@dataclass(frozen=True)
class Split:
    pixels: np.ndarray   # N × 32 × 32, uint8
    targets: np.ndarray  # N, int64, индекс в CLASSES
    ids: list[str]
    styles: list[str]


def _rgb(image: Image.Image) -> Image.Image:
    oriented = ImageOps.exif_transpose(image)
    if "A" not in oriented.getbands() and "transparency" not in oriented.info:
        return oriented.convert("RGB")
    rgba = oriented.convert("RGBA")
    alpha = rgba.getchannel("A")
    # Фон выбираем контрастным к видимым пикселям: белая фигура тоже остаётся видна.
    visible = np.asarray(rgba.convert("L"))[np.asarray(alpha) > 127]
    background = "black" if visible.size and np.median(visible) > 127 else "white"
    rgb = Image.new("RGB", rgba.size, background)
    rgb.paste(rgba.convert("RGB"), mask=alpha)
    return rgb


def prepare_image(image: Image.Image) -> np.ndarray:
    """Выделить единственную фигуру в кадре с небольшим полем однородного фона.

    Медиана края оценивает цвет фона. В одном канале сохраняется контраст
    штрихов с этим фоном. Пропорциональное масштабирование вписывает фигуру
    в центральную часть поля 32×32. Малые вариации полей и положения сохранены.
    """
    rgb = _rgb(image)
    # Для больших игровых скриншотов ограничиваем промежуточные массивы.
    rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
    raw = np.asarray(rgb, dtype=np.int16)
    edges = np.concatenate((raw[0], raw[-1], raw[:, 0], raw[:, -1]))
    background = np.median(edges, axis=0).astype(np.int16)
    contrast = np.abs(raw - background).max(axis=2)
    peak = float(np.percentile(contrast, 99))
    if peak < 10:
        raise ValueError("Фигура с различимым контрастом занимает менее 1% кадра")
    edge_contrast = np.abs(edges - background).max(axis=1)
    # Нижний порог подавляет шум сжатия и слабую сетку игрового поля.
    threshold = max(7, 0.15 * peak, min(0.4 * peak, np.percentile(edge_contrast, 95) + 3))
    foreground = contrast > threshold
    ys, xs = np.where(foreground)
    if not len(xs):
        raise ValueError("На фрагменте не видна фигура")
    x1, x2, y1, y2 = int(xs.min()), int(xs.max() + 1), int(ys.min()), int(ys.max() + 1)
    gray = np.where(foreground, np.clip(contrast * (255.0 / peak), 0, 255), 0).astype(np.uint8)
    piece = Image.fromarray(gray[y1:y2, x1:x2])
    # Между 23 и 28 px на длинной стороне, в зависимости от исходного масштаба.
    fraction = max(piece.width / rgb.width, piece.height / rgb.height)
    extent = int(round(22 + 6 * fraction))
    scale = extent / max(piece.size)
    target = tuple(max(1, round(side * scale)) for side in piece.size)
    piece = piece.resize(target, Image.Resampling.BOX if scale <= 1 else Image.Resampling.BILINEAR)
    dx = round(4 * ((x1 + x2) / (2 * rgb.width) - 0.5))
    dy = round(4 * ((y1 + y2) / (2 * rgb.height) - 0.5))
    frame = Image.new("L", (32, 32))
    frame.paste(piece, ((32 - piece.width) // 2 + dx, (32 - piece.height) // 2 + dy))
    return np.asarray(frame)


def _geometry(label: str, turns: int) -> np.ndarray:
    matrix = np.array([[cell == "1" for cell in row] for row in SHAPES[label]])
    return np.rot90(matrix, turns)


def _paint_piece(label: str, style: str, turns: int, rng: np.random.Generator) -> Image.Image:
    cells = _geometry(label, turns)
    unit = int(rng.integers(12, 28))
    gap = int(rng.integers(0, 3))
    border = int(rng.integers(1, 4))
    width, height = cells.shape[1] * unit, cells.shape[0] * unit
    left, top, right, bottom = rng.integers(4, unit + 8, size=4).tolist()
    dark = bool(rng.integers(2))
    low, high = (8, 75) if dark else (176, 245)
    bg = rng.integers(low, high, size=3)
    low, high = (87, 255) if dark else (0, 159)
    fg = rng.integers(low, high, size=3)
    # Делает различимым даже случай близких цветов, независимо от класса.
    if np.abs(fg - bg).max() < 65:
        fg = 255 - bg

    def tone(ratio: float) -> tuple[int, int, int]:
        return tuple(np.rint(bg + (fg - bg) * ratio).astype(int).tolist())

    canvas = Image.new("RGB", (width + left + right, height + top + bottom), tone(0))
    draw = ImageDraw.Draw(canvas)
    body = float(rng.uniform(0.67, 0.92))
    for row, col in np.argwhere(cells).tolist():
        x, y = left + col * unit, top + row * unit
        xx, yy = x + unit - gap - 1, y + unit - gap - 1
        draw.rectangle((x, y, xx, yy), fill=tone(body))
        if style == "bevel":
            draw.line([(x, yy), (x, y), (xx, y)], fill=tone(1), width=border)
            draw.line([(x, yy), (xx, yy), (xx, y)], fill=tone(0.47), width=border)
        elif style == "inset":
            draw.rectangle((x + border, y + border, xx - border, yy - border), fill=tone(1))
        elif style == "frame":
            draw.rectangle((x, y, xx, yy), outline=tone(1), width=border)
            draw.rectangle((x + border, y + border, xx - border, yy - border), outline=tone(0.5))
        elif style == "stripe":
            draw.rectangle((x, y + 1, xx, y + border), fill=tone(1))
            draw.rectangle((x, yy - border, xx, yy), fill=tone(0.55))
    return canvas


def _make_split(styles, each, rng, seen) -> Split:
    pixels, targets, ids, style_names = [], [], [], []
    for style in styles:
        for index, label in enumerate(CLASSES):
            for number in range(each):
                # Вращения равномерны; отражение поменяло бы J/L либо S/Z.
                for attempt in range(1000):
                    image = _paint_piece(label, style, number % 4, rng)
                    sample = prepare_image(image)
                    digest = hashlib.sha256(sample.tobytes()).digest()
                    if digest not in seen:
                        break
                else:
                    raise RuntimeError(f"Не удалось получить новый образец {style}/{label}/{number}")
                seen.add(digest)
                pixels.append(sample)
                targets.append(index)
                ids.append(f"procedural/{style}/{label}/{number:03d}")
                style_names.append(style)
    return Split(np.stack(pixels), np.asarray(targets, dtype=np.int64), ids, style_names)


def build_splits() -> tuple[Split, Split]:
    """Фиксированные оформления train/val; общая проверка уникальности после 32×32."""
    train_seed, val_seed = np.random.SeedSequence(SEED).spawn(2)
    seen = set()
    train = _make_split(TRAIN_STYLES, 64, np.random.default_rng(train_seed), seen)
    val = _make_split(VAL_STYLES, 28, np.random.default_rng(val_seed), seen)
    return train, val
