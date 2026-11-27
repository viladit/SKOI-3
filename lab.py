"""СКОИ 3.1. CNN определяет, является ли падающая фигура Тетриса квадратом."""
import argparse
import csv
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

from figures import LABELS, binary_label, make_data, prepare_image

ROOT = Path(__file__).resolve().parent
NAMES = ("Квадрат", "Другая")
EPOCHS = 25


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 8 * 8, 2),
    )


def tensor(pixels):
    return torch.from_numpy(np.stack(pixels)).unsqueeze(1).float() / 255


def fingerprint(pixels):
    return sha256(pixels.tobytes()).hexdigest()


@torch.inference_mode()
def measure(model, inputs, targets):
    model.eval()
    logits = model(inputs)
    return nn.functional.cross_entropy(logits, targets).item(), logits.argmax(1).numpy()


def metrics(targets, predicted):
    matrix = np.zeros((2, 2), dtype=int)
    np.add.at(matrix, (targets, predicted), 1)
    return {"correct": int(matrix.trace()), "total": len(targets),
            "accuracy": float(matrix.trace() / len(targets)), "classes": list(LABELS),
            "confusion_matrix": matrix.tolist()}


def confusion(ax, result):
    matrix = np.asarray(result["confusion_matrix"])
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set(xlabel="Прогноз", ylabel="Истинная метка", xticks=(0, 1), xticklabels=NAMES,
           yticks=(0, 1), yticklabels=NAMES, title=f"Верно {result['correct']} из {result['total']}")
    for (y, x), value in np.ndenumerate(matrix):
        ax.text(x, y, str(value), ha="center", va="center", fontsize=16,
                color="white" if value > matrix.max() / 2 else "#163040")


def train(out):
    x, y, vx, vy = make_data()
    train_x, train_y = tensor(x), torch.from_numpy(y)
    val_x, val_y = tensor(vx), torch.from_numpy(vy)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model = cnn()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    history, best_loss = [], float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(y)).split(8):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
        tl, tp = measure(model, train_x, train_y)
        vl, vp = measure(model, val_x, val_y)
        history.append(dict(epoch=epoch, train_loss=tl, val_loss=vl,
                            train_accuracy=float((tp == y).mean()), val_accuracy=float((vp == vy).mean())))
        if vl < best_loss:
            best_loss, best_epoch, weights = vl, epoch, deepcopy(model.state_dict())

    torch.save({"weights": weights, "development": [fingerprint(a) for a in (*x, *vx)],
                "classes": list(LABELS), "preprocessing": sha256((ROOT / "figures.py").read_bytes()).hexdigest()},
               out / "model.pt")
    model, _ = restore(out / "model.pt")
    loss, pred = measure(model, val_x, val_y)
    result = metrics(vy, pred)
    result.update(loss=loss, best_epoch=best_epoch, history=history, truth=vy.tolist(), predicted=pred.tolist())
    (out / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), layout="constrained")
    for ax, metric, title in zip(axes[:2], ("loss", "accuracy"), ("Перекрёстная энтропия", "Доля верных ответов")):
        for split, color in (("train", "#137463"), ("val", "#b95321")):
            ax.plot(range(1, EPOCHS + 1), [row[f"{split}_{metric}"] for row in history],
                    color=color, label=split, lw=2)
        ax.axvline(best_epoch, color="#5d6468", linestyle=":", label=f"Выбрана эпоха {best_epoch}")
        ax.set(xlabel="Эпоха", title=title)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    confusion(axes[2], result)
    fig.savefig(out / "validation.png", dpi=150)
    plt.close(fig)
    return result


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["classes"] != list(LABELS) or saved["preprocessing"] != sha256((ROOT / "figures.py").read_bytes()).hexdigest():
        raise ValueError("Веса несовместимы с текущими классами или предобработкой.")
    model = cnn()
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, set(saved["development"])


def validate_count(labels):
    if len(labels) < 50:
        raise ValueError(f"По ТЗ нужно минимум 50 игровых кадров. Сейчас {len(labels)}.")
    if set(labels) != set(LABELS):
        raise ValueError("Для проверки обоих ответов соберите и квадраты, и другие фигуры.")


def load_test(folder, development_hashes):
    manifest = folder / "labels.csv"
    if not manifest.is_file():
        raise ValueError("Сначала соберите игровые кадры через tools/collect.py или укажите папку с labels.csv.")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["filename", "label", "session", "source"]:
            raise ValueError("Нужен заголовок filename,label,session,source.")
        rows = list(reader)
    for row in rows:
        if None in row or not all(s and s.strip() for s in row.values()):
            raise ValueError("В CSV нужны имя файла, метка, игровая сессия и источник каждого кадра.")
        row["label"] = binary_label(row["label"])
    labels = [row["label"] for row in rows]
    validate_count(labels)
    names = [row["filename"] for row in rows]
    files = {p.name for p in folder.iterdir() if p.name not in ("labels.csv", ".DS_Store")}
    if set(names) != files or len(names) != len(files):
        raise ValueError("Файлы и строки в labels.csv должны соответствовать друг другу один к одному.")
    images, seen = [], set()
    for row in rows:
        name = row["filename"]
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise ValueError(f"Ожидается отдельное изображение PNG/JPEG: {name}")
        with Image.open(path) as img:
            if img.format not in ("PNG", "JPEG") or getattr(img, "n_frames", 1) != 1:
                raise ValueError(f"Ожидается один кадр: {name}")
            rgb = ImageOps.exif_transpose(img).convert("RGBA")
            original = (rgb.size, fingerprint(rgb))
            pixels = prepare_image(img)
        if original in seen:
            raise ValueError(f"Повтор исходного изображения: {name}")
        # Distinct real screenshots of a square can map to the same 32×32 silhouette.
        row["matches_development_input"] = fingerprint(pixels) in development_hashes
        seen.add(original)
        images.append(pixels)
    return rows, np.stack(images), np.array([LABELS.index(label) for label in labels])


def evaluate(folder, weights, out):
    model, development = restore(weights)
    rows, images, targets = load_test(folder, development)
    loss, pred = measure(model, tensor(images), torch.from_numpy(targets))
    result = metrics(targets, pred)
    result["loss"] = loss
    result["matches_development_input"] = sum(row["matches_development_input"] for row in rows)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], "prediction"])
        writer.writeheader()
        for row, p in zip(rows, pred):
            writer.writerow(dict(row, prediction=LABELS[p]))
    fig, ax = plt.subplots(figsize=(4, 3.4), layout="constrained")
    confusion(ax, result)
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train").add_argument("--out", type=Path, default=ROOT / "runs" / "train")
    test = commands.add_parser("test")
    test.add_argument("--data", type=Path, default=ROOT / "data" / "own_test")
    test.add_argument("--out", type=Path, default=ROOT / "results" / "test")
    predict = commands.add_parser("predict")
    predict.add_argument("image", type=Path)
    for cmd in (test, predict):
        cmd.add_argument("--model", type=Path, default=ROOT / "results" / "model.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.action == "predict":
            model, _ = restore(args.model)
            with Image.open(args.image) as img, torch.inference_mode():
                print(NAMES[int(model(tensor([prepare_image(img)])).argmax(1).item())])
            return
        if args.out.exists():
            raise ValueError(f"Папка {args.out} уже существует. Для повтора укажите новый --out.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            output = Path(tmp) / "report"
            output.mkdir()
            result = train(output) if args.action == "train" else evaluate(args.data, args.model, output)
            output.rename(args.out)
        print(f"Верно {result['correct']} из {result['total']} ({result['accuracy']:.0%}). {args.out}")
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
