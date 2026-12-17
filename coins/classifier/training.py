"""Shared training data and ridge regression."""
import csv
from collections import Counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from torchvision.transforms import functional as transforms

from model import ROOT, CHECKPOINT, CLASSES, DEVICE, model_input, prepare

COINS = ROOT / "coins"
USE_BF16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()


def training_photos():
    with (COINS / "train.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # Split the weight across photos of the same side of a coin.
    counts = Counter((row["group"], row["side"]) for row in rows)
    for row in rows:
        row["weight"] = 1 / counts[row["group"], row["side"]]
        row["label"] = CLASSES.index(row["coin"])
        row["path"] = COINS / row["file"]
    return rows


def rotations(photo, mean, std, interpolation):
    # Match the corners to the grey border after rotation.
    image = model_input(prepare(photo), mean, std, interpolation)[0]
    fill = [(245 / 255 - offset) / scale for offset, scale in zip(mean, std)]
    return torch.stack([transforms.rotate(image, angle, fill=fill) for angle in range(0, 360, 45)])


def fit_head(features, labels, weights):
    """Fit one score per coin using weighted ridge regression."""
    labels = torch.tensor(labels, device=DEVICE)
    weights = torch.tensor(weights, device=DEVICE, dtype=torch.float64)
    for coin in range(len(CLASSES)):
        weights[labels == coin] /= weights[labels == coin].sum()

    # Split each photo’s weight across its rotations.
    views = features.shape[1]
    weights = (weights / views).repeat_interleave(views).float()
    weights /= weights.sum()
    targets = F.one_hot(labels, len(CLASSES)).float().repeat_interleave(views, dim=0)

    features = F.normalize(features.float(), dim=-1).flatten(0, 1)
    mean = features.mean(dim=0)
    inputs = F.pad(features - mean, (0, 1), value=1)
    # Use the square root because the fit squares each error.
    scale = weights.sqrt()[:, None]
    inputs *= scale
    targets *= scale

    regularization = 1e-5 * torch.eye(inputs.shape[1], device=DEVICE)
    head = torch.linalg.solve(inputs.T @ inputs + regularization, inputs.T @ targets)
    return mean, head


def save_checkpoint(filename, parameters):
    folder = CHECKPOINT / "retrained"
    folder.mkdir(exist_ok=True)
    save_file({key: value.cpu().contiguous() for key, value in parameters.items()}, str(folder / filename))
    print("Saved", folder / filename)
