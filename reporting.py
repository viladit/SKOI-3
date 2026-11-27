"""Save learning curves and classification results from actual model outputs."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TRAIN_COLOR = "#08685e"
VAL_COLOR = "#b25024"


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, content):
    Path(path).write_text(
        json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def plot_learning(history, best_epoch, destination):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Перекрёстная энтропия", "Доля верных ответов")):
        for split, color in (("train", TRAIN_COLOR), ("val", VAL_COLOR)):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history],
                    label=split, color=color, linewidth=2, marker=".", markersize=5)
        ax.axvline(best_epoch, color="#565e60", ls=":", lw=1.5, label=f"Выбор по val · эпоха {best_epoch}")
        ax.set(title=title, xlabel="Эпоха", xlim=(0.5, epochs[-1] + 0.5))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(top=1.01)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def classification_summary(actual, predicted, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    count = int(matrix.sum())
    correct = int(np.trace(matrix))
    return {
        "classes": list(classes),
        "count": count,
        "correct": correct,
        "accuracy": correct / count,
        "by_class": {
            label: {"correct": int(matrix[i, i]), "count": int(matrix[i].sum())}
            for i, label in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }


def plot_confusion(summary, name, destination):
    matrix = np.array(summary["confusion_matrix"])
    labels = summary["classes"]
    fig, ax = plt.subplots(figsize=(4.0, 3.8), layout="constrained")
    palette = LinearSegmentedColormap.from_list("teal", ["#f2f6f5", TRAIN_COLOR])
    ax.imshow(matrix, cmap=palette, vmin=0)
    ax.set(title=f"{name} · {summary['correct']} из {summary['count']} верно",
           xlabel="Прогноз", ylabel="Истинный класс",
           xticks=range(len(labels)), xticklabels=labels,
           yticks=range(len(labels)), yticklabels=labels)
    ax.tick_params(length=0)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=17,
                color="white" if value > matrix.max() / 2 else "#172923")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_val_examples(split, predicted, classes, destination):
    """Показать реальные входы CNN, чередуя стили и повороты из валидации."""
    styles = np.asarray(split.styles)
    names = sorted(set(split.styles))
    fig, axes = plt.subplots(1, len(classes), figsize=(10.6, 2.3), layout="constrained")
    fig.suptitle("Валидация  ·  истинная фигура → прогноз CNN", fontsize=15)
    for index, (label, ax) in enumerate(zip(classes, axes)):
        style = names[index % len(names)]
        candidates = np.flatnonzero((split.targets == index) & (styles == style))
        position = candidates[index % 4]
        ax.imshow(split.pixels[position], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax.set_title(f"{label} → {classes[predicted[position]]}", fontsize=12)
        ax.set_xlabel(style, fontsize=9, color="#475456")
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_example(original, prepared, truth, prediction, destination):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.0), layout="constrained")
    for ax, pixels, title in zip(axes, (original, prepared), ("Оригинал", "Вход CNN")):
        ax.imshow(pixels, cmap="gray", interpolation="nearest",
                  vmin=0, vmax=255 if title == "Оригинал" else 1)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Метка {truth}  ·  прогноз {prediction}")
    fig.savefig(destination, dpi=150)
    plt.close(fig)
