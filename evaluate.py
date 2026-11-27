"""Evaluate a frozen Tetris CNN on a separately collected, hand-labelled test."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

import tetris_data
from predict import digest, load_frozen, predict_logits
from own_data import audit_own_data
from reporting import classification_summary, plot_confusion, plot_example, save_csv, save_json

ROOT = Path(__file__).resolve().parent


def choose_example(logits, actual):
    top_two = logits.topk(2, dim=1).values
    margin = top_two[:, 0] - top_two[:, 1]
    wrong = torch.nonzero(logits.argmax(1) != actual).flatten()
    if len(wrong):
        return int(wrong[margin[wrong].argmax()]), "largest_margin_error"
    return int(margin.argmin()), "smallest_margin_correct"


def prepare_test(samples, development):
    images = []
    hashes = []
    for sample in samples:
        with Image.open(sample.path) as picture:
            pixels = tetris_data.prepare_image(picture)
        if pixels.shape != (32, 32) or pixels.dtype != np.uint8 or pixels.max() == pixels.min():
            raise ValueError(f"Некорректный вход после предобработки: {sample.filename}")
        fingerprint = sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
        if fingerprint in development:
            raise ValueError(f"{sample.filename}: вход совпадает с примером из train/val. Проверьте источник.")
        hashes.append(fingerprint)
        images.append(pixels)
    return np.stack(images), hashes


def evaluate(data, model_path, out):
    if out.exists():
        raise ValueError(f"Каталог результата уже существует: {out}. Для отдельного повтора укажите другой --out.")
    model, frozen = load_frozen(model_path)
    classes = tuple(frozen["classes"])
    development_file = model_path.with_name("development_fingerprints.txt")
    if digest(development_file) != frozen["development_sha256"]:
        raise ValueError("Отпечатки train/val расходятся с зафиксированной моделью")
    samples = audit_own_data(data, classes, min_per_class=7, min_total=50)
    pixels, input_hashes = prepare_test(samples, set(development_file.read_text().splitlines()))
    actual = torch.tensor([classes.index(sample.label) for sample in samples])
    torch.set_num_threads(1)
    with torch.inference_mode():
        logits = predict_logits(model, pixels)
        probs = logits.softmax(dim=1)
        predicted = logits.argmax(dim=1)
        loss = F.cross_entropy(logits, actual).item()
    summary = classification_summary(actual.numpy(), predicted.numpy(), classes)
    pos, selection = choose_example(logits, actual)
    summary.update({
        "loss": loss,
        "weights_sha256": digest(model_path),
        "labels_sha256": digest(data / "labels.csv"),
        "development_input_matches": 0,
        "distinct_model_inputs": len(set(input_hashes)),
        "example": {"filename": samples[pos].filename, "selection": selection},
    })
    rows = []
    for sample, index, prob, fingerprint in zip(samples, predicted.tolist(), probs, input_hashes):
        rows.append({"filename": sample.filename, "label": sample.label, "prediction": classes[index],
                     "confidence": float(prob[index]), "session": sample.session, "source": sample.source,
                     "file_sha256": digest(sample.path), "input_sha256": fingerprint})
    # Publish the complete run together. A failed audit or plot leaves no partial test report.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".test-run-") as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        save_csv(stage / "predictions.csv", rows)
        save_json(stage / "metrics.json", summary)
        plot_confusion(summary, "Независимый тест", stage / "confusion.png")
        with Image.open(samples[pos].path) as img:
            original = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
        plot_example(original, pixels[pos] / 255, samples[pos].label, classes[int(predicted[pos])],
                     stage / "example.png")
        stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "own_test")
    parser.add_argument("--model", type=Path, default=ROOT / "results" / "model.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "test")
    args = parser.parse_args()
    try:
        result = evaluate(args.data, args.model, args.out)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Оценка не выполнена. {exc}\n")
    print(f"Test: {result['correct']} / {result['count']} = {result['accuracy']:.2%}. {args.out}")


if __name__ == "__main__":
    main()
