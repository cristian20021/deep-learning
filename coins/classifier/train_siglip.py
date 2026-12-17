"""Train a linear classifier on frozen SigLIP2 features."""
import io
import math
import random

import timm
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from safetensors import safe_open

from torchvision.transforms import InterpolationMode, functional as transforms

from model import CHECKPOINT, DEVICE, SIGLIP, read_photo
from training import USE_BF16, fit_head, rotations, save_checkpoint, training_photos


def augmented_views(photo, checksum):
    # Use the same random changes each time we train on this photo.
    rng = random.Random(int(checksum[:16], 16) ^ 20261201)
    photo = ImageOps.autocontrast(photo, cutoff=1, preserve_tone=True)
    photo.thumbnail((768, 768), Image.Resampling.LANCZOS)
    batch = []
    for angle in range(0, 360, 45):
        image = ImageEnhance.Brightness(photo).enhance(rng.uniform(0.8, 1.2))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.85, 1.15))
        image = image.rotate(angle + rng.uniform(-20, 20), resample=Image.Resampling.BICUBIC,
                             expand=True, fillcolor=(245, 245, 245))

        # Keep the whole rim visible when shifting the coin.
        side = math.ceil(max(image.size) * rng.uniform(1.15, 1.35))
        frame = Image.new("RGB", (side, side), (245, 245, 245))
        left = (side - image.width) // 2
        top = (side - image.height) // 2
        shift = round(side * 0.03)
        frame.paste(image, (left + rng.randint(-shift, shift), top + rng.randint(-shift, shift)))
        frame = frame.resize((384, 384), Image.Resampling.BICUBIC)

        # Add a little blur and JPEG compression.
        if rng.random() < 0.5:
            frame = frame.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 0.6)))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=rng.randint(70, 95))
        with Image.open(buffer) as jpeg:
            tensor = transforms.to_tensor(jpeg.convert("RGB"))
            batch.append(transforms.normalize(tensor, [0.5] * 3, [0.5] * 3))
    return torch.stack(batch).to(DEVICE)


def load_encoder():
    # The saved model still has the original SigLIP2 encoder.
    encoder = timm.create_model(SIGLIP, num_classes=0, global_pool="")
    with safe_open(str(CHECKPOINT / "coins.safetensors"), framework="pt") as saved:
        weights = {key.removeprefix("siglip."): saved.get_tensor(key)
                   for key in saved.keys() if key.startswith("siglip.")}
        encoder.load_state_dict(weights)
    return encoder.to(DEVICE).eval().requires_grad_(False)


@torch.no_grad()
def train():
    rows = training_photos()
    print("Extracting SigLIP2 features from", len(rows), "photos using", DEVICE, flush=True)
    encoder = load_encoder()
    embeddings, labels, weights = [], [], []

    for index, row in enumerate(rows, start=1):
        photo = read_photo(row["path"])
        original = rotations(photo, [0.5] * 3, [0.5] * 3, InterpolationMode.BICUBIC)
        augmented = augmented_views(photo, row["sha256"])
        weight = row["weight"] * float(row["siglip_weight"])

        # Each variation counts half as much as an original.
        for images, importance in [(original, weight), (augmented, weight / 2)]:
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=USE_BF16):
                patches = encoder.forward_features(images)
                embeddings.append(patches.mean(dim=1).float())
            labels.append(row["label"])
            weights.append(importance)
        if index % 100 == 0:
            print(index, "photos processed", flush=True)

    mean, head = fit_head(torch.stack(embeddings), labels, weights)
    save_checkpoint("siglip_head.safetensors", {"mean": mean, "classifier": head})


if __name__ == "__main__":
    train()
