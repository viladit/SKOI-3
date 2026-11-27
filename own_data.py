"""Проверка собственных изображений и их разметки до вызова модели."""

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, ImageStat


@dataclass(frozen=True)
class OwnSample:
    path: Path
    filename: str
    label: str
    session: str
    source: str


FIELDS = ("filename", "label", "session", "source")
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


def _signature(path: Path):
    try:
        # verify() checks the container. load() also forces full pixel decoding.
        with Image.open(path) as image:
            if image.format != FORMATS[path.suffix.lower()] or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Ожидается одно изображение формата {path.suffix}")
            image.verify()
        with Image.open(path) as image:
            image.load()
            oriented = ImageOps.exif_transpose(image)
            # Canvas PNGs may have an alpha channel. Display them on white.
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                layer = oriented.convert("RGBA")
                rgb = Image.new("RGB", layer.size, "white")
                alpha = layer.getchannel("A")
                rgb.paste(layer, mask=alpha)
                if rgb.getextrema() == ((255, 255),) * 3 and alpha.getextrema()[0] < alpha.getextrema()[1]:
                    # White pixels on transparent background need a dark matte.
                    rgb = Image.new("RGB", layer.size, "black")
                    rgb.paste(layer, mask=alpha)
            else:
                rgb = oriented.convert("RGB")
        if all(low == high for low, high in rgb.getextrema()):
            raise ValueError("Однотонное изображение")
        digest = hashlib.sha256(rgb.tobytes()).digest()
        size = rgb.size
        rgb.thumbnail((64, 64), Image.Resampling.LANCZOS)
        return size, digest, rgb
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def _read_samples(root: Path, labels: tuple[str, ...]) -> list[OwnSample]:
    manifest = root / "labels.csv"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Отсутствует обычный файл разметки {manifest}")

    samples = []
    seen_names = set()
    try:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"Ожидается заголовок {','.join(FIELDS)}")
            for row in reader:
                if None in row or any(not (row[key] or "").strip() for key in FIELDS):
                    raise ValueError(f"Строка {reader.line_num}: нужны четыре непустых поля")
                name, label, session, source = (row[key].strip() for key in FIELDS)
                if (Path(name).name != name or "\\" in name or ":" in name
                        or name.startswith(".") or Path(name).suffix.lower() not in FORMATS):
                    raise ValueError(f"Недопустимое имя изображения: {name!r}")
                if name.casefold() in seen_names:
                    raise ValueError(f"Повтор имени в CSV: {name}")
                if label not in labels:
                    raise ValueError(f"{name}: неизвестная метка {label!r}")
                seen_names.add(name.casefold())
                samples.append(OwnSample(root / name, name, label, session, source))
    except (csv.Error, OSError, UnicodeError) as exc:
        raise ValueError(f"{manifest.name}: {exc}") from exc
    return samples


def audit_own_data(
    test_dir: Path | str, labels: tuple[str, ...], min_per_class: int = 1, *, min_total: int = 0,
) -> list[OwnSample]:
    """Проверить плоский каталог PNG/JPG и вернуть разметку в порядке CSV.

    source и session сохраняют введённые автором сведения о происхождении.
    Проверка копий не устанавливает авторство каждого рисунка.
    """
    if min_per_class < 1 or min_total < 0 or not labels or len(set(labels)) != len(labels):
        raise ValueError("Проверьте названия классов и минимальное число примеров")
    root = Path(test_dir).resolve()
    samples = _read_samples(root, labels)
    names = {sample.filename for sample in samples}
    # Finder can create .DS_Store even in a freshly exported test directory.
    disk = {entry.name for entry in root.iterdir() if entry.name not in {"labels.csv", ".DS_Store"}}
    if disk != names:
        raise ValueError(f"Различаются каталог и CSV. Отсутствуют {sorted(names - disk)}, "
                         f"лишние {sorted(disk - names)}")
    seen_pixels = {}
    previews = []
    for sample in samples:
        if sample.path.is_symlink() or not sample.path.is_file():
            raise ValueError(f"{sample.filename}: нужен обычный файл")
        size, digest, preview = _signature(sample.path)
        previous = seen_pixels.get((size, digest))
        if previous is not None:
            raise ValueError(f"Копия изображения: {previous} и {sample.filename}")
        seen_pixels[(size, digest)] = sample.filename
        is_jpeg = sample.path.suffix.lower() != ".png"
        # A JPEG copy changes pixel values. Check conservative visual similarity
        # only for same-size pairs involving JPEG, independently of their labels.
        for other_size, other_is_jpeg, other_name, other_preview in previews:
            if size != other_size or not (is_jpeg or other_is_jpeg):
                continue
            diff = ImageChops.difference(preview, other_preview)
            if max(ImageStat.Stat(diff).rms) <= 2 and max(hi for _, hi in diff.getextrema()) <= 18:
                raise ValueError(f"Возможная JPEG-копия: {other_name} и {sample.filename}. "
                                 "Проверьте оригиналы до оценки.")
        previews.append((size, is_jpeg, sample.filename, preview))

    counts = Counter(sample.label for sample in samples)
    for label in labels:
        if counts[label] < min_per_class:
            raise ValueError(f"Класс {label}: собрано {counts[label]}, нужно минимум {min_per_class}")
    if len(samples) < min_total:
        raise ValueError(f"Всего собрано {len(samples)}, нужно минимум {min_total}")
    return samples
