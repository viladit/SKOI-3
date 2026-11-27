"""Recognize one manually cropped tetromino using the saved CPU checkpoint."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import tetris_data
from network import TetrisCNN

DEFAULT_MODEL = Path(__file__).resolve().parent / "results" / "model.pt"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_frozen(model_path):
    frozen = torch.load(model_path, map_location="cpu", weights_only=True)
    if tuple(frozen["classes"]) != tetris_data.CLASSES:
        raise ValueError("Порядок классов расходится с зафиксированной моделью.")
    if frozen["preprocess_sha256"] != digest(Path(tetris_data.__file__)):
        raise ValueError("Код предобработки расходится с зафиксированной моделью.")
    model = TetrisCNN()
    model.load_state_dict(frozen["state_dict"])
    model.eval()
    return model, frozen


@torch.inference_mode()
def predict_logits(model, pixels):
    inputs = torch.from_numpy(np.stack(pixels)).unsqueeze(1).float().div(255)
    return model(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="PNG/JPG с одной выделенной фигурой")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        model, _ = load_frozen(args.model)
        with Image.open(args.image) as image:
            pixels = tetris_data.prepare_image(image)
        logits = predict_logits(model, [pixels])[0]
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    probs = logits.softmax(dim=0)
    index = int(probs.argmax())
    print(f"Прогноз: {tetris_data.CLASSES[index]}. Softmax: {float(probs[index]):.2%}")


if __name__ == "__main__":
    main()
