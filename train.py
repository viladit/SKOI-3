"""Обучение на процедурном train, выбор эпохи и оценка на отдельном val."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tetris_data
from network import EPOCHS, TetrisCNN, fit, measure, to_tensors
from reporting import classification_summary, plot_confusion, plot_learning, plot_val_examples, save_csv, save_json
from tetris_data import CLASSES, build_splits

DEFAULT_OUT = Path(__file__).resolve().parent / "results"


def run(out: Path):
    out = Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Каталог результата уже занят: {out}. Укажите новый каталог через --out.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tetris-training-", dir=out.parent) as directory:
        staged = Path(directory)
        summary = _train_into(staged)
        # Publish a complete run. A failed or simultaneous run cannot replace it.
        staged.replace(out)
    print(f"Эпоха {summary['best_epoch']}/{EPOCHS}, val loss {summary['loss']:.6f}, "
          f"accuracy {summary['correct']}/{summary['count']}. Результаты в {out}")


def _train_into(out: Path):
    train, val = build_splits()
    train_images, train_labels = to_tensors(train)
    val_images, val_labels = to_tensors(val)
    model, best_epoch, history = fit(train_images, train_labels, val_images, val_labels)

    # Each line hashes the uint8 32×32 image before the shared division by 255.
    fingerprints = sorted(hashlib.sha256(pixels.tobytes()).hexdigest()
                          for split in (train, val) for pixels in split.pixels)
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Обнаружены повторы внутри train/val или между ними")
    fingerprint_bytes = ("\n".join(fingerprints) + "\n").encode("ascii")
    (out / "development_fingerprints.txt").write_bytes(fingerprint_bytes)
    model_path = out / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "classes": list(CLASSES),
        "preprocess_sha256": hashlib.sha256(Path(tetris_data.__file__).read_bytes()).hexdigest(),
        "development_sha256": hashlib.sha256(fingerprint_bytes).hexdigest(),
        "best_epoch": best_epoch,
    }, model_path)
    # Save metrics and predictions of the actual artifact a reader will load.
    restored = TetrisCNN()
    restored.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True)["state_dict"])
    loss, _, logits = measure(restored, val_images, val_labels)
    predicted = logits.argmax(1).numpy()
    summary = classification_summary(val.targets, predicted, CLASSES)
    summary.update(loss=loss, best_epoch=best_epoch)
    save_csv(out / "history.csv", history)
    plot_learning(history, best_epoch, out / "curves.png")
    save_csv(out / "val_predictions.csv", [
        {"id": sample_id, "true": CLASSES[truth], "pred": CLASSES[pred]}
        for sample_id, truth, pred in zip(val.ids, val.targets, predicted, strict=True)
    ])
    save_json(out / "val_metrics.json", summary)
    plot_confusion(summary, "Валидация", out / "val_confusion.png")
    plot_val_examples(val, predicted, CLASSES, out / "val_examples.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Каталог для отчёта и весов")
    args = parser.parse_args()
    try:
        run(args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
