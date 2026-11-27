"""CNN для семи тетрамино. На входе N×1×32×32, яркости от 0 до 1."""

from copy import deepcopy

import torch
from torch import nn

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 16
CPU_THREADS = 2


class TetrisCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 48),
            nn.ReLU(),
            nn.Linear(48, 7),
        )


def to_tensors(split):
    images = torch.from_numpy(split.pixels).unsqueeze(1).float().div(255)
    targets = torch.from_numpy(split.targets)
    return images, targets


@torch.inference_mode()
def measure(model, images, labels):
    model.eval()
    logits = torch.cat([model(batch) for batch in images.split(BATCH_SIZE)])
    loss = nn.functional.cross_entropy(logits, labels).item()
    correct = int((logits.argmax(dim=1) == labels).sum())
    return loss, correct / len(labels), logits


def fit(train_images, train_labels, val_images, val_labels, epochs=EPOCHS):
    if epochs < 1:
        raise ValueError("Нужна хотя бы одна эпоха")
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    model = TetrisCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sampler = torch.Generator().manual_seed(SEED)
    history = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_labels), generator=sampler).split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(train_images[indices])
            loss = nn.functional.cross_entropy(logits, train_labels[indices])
            loss.backward()
            optimizer.step()
        train_loss, train_acc, _ = measure(model, train_images, train_labels)
        val_loss, val_acc, _ = measure(model, val_images, val_labels)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_accuracy": train_acc, "val_accuracy": val_acc,
        })
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history
