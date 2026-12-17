"""Fine-tune DINOv3 on the six Danish coins."""
from collections import Counter

import timm
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from model import CHECKPOINT, CLASSES, DEVICE, DINO, prepare, read_photo
from training import USE_BF16, fit_head, rotations, save_checkpoint, training_photos

EPOCHS = 6
BATCH_SIZE = 8
SEED = 20261111
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def features(encoder, images):
    tokens = encoder.forward_features(images)
    patches = tokens[:, encoder.num_prefix_tokens:]
    return torch.cat([tokens[:, 0], patches.mean(dim=1)], dim=1).float()


@torch.no_grad()
def initial_head(encoder, rows):
    # Fit the classifier before updating any DINOv3 layers.
    encoder.eval()
    embeddings = []
    for row in rows:
        images = rotations(read_photo(row["path"]), MEAN, STD, transforms.InterpolationMode.BILINEAR)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=USE_BF16):
            embeddings.append(features(encoder, images))

    labels = [row["label"] for row in rows]
    weights = [row["weight"] for row in rows]
    mean, coefficients = fit_head(torch.stack(embeddings), labels, weights)

    # Adjust the bias for the feature mean and scale both terms by 1/0.1.
    head = nn.Linear(1536, len(CLASSES))
    coefficients, mean = coefficients.cpu(), mean.cpu()
    head.weight.copy_(coefficients[:-1].T / 0.1)
    head.bias.copy_((coefficients[-1] - mean @ coefficients[:-1]) / 0.1)
    return head.to(DEVICE)


class CoinPhotos(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.augment = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.RandomAffine(180, translate=(0.025, 0.025), scale=(0.9, 1.0), fill=(245, 245, 245)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.augment(prepare(read_photo(row["path"]))), row["label"]


def training_loader(rows):
    # Count each coin once, even if it appears in several photos.
    groups = {row["group"]: row["coin"] for row in rows}
    counts = Counter(groups.values())
    weights = [row["weight"] / counts[row["coin"]] for row in rows]
    sampler = WeightedRandomSampler(weights, len(rows), replacement=True)
    return DataLoader(CoinPhotos(rows), batch_size=BATCH_SIZE, sampler=sampler)


def train():
    rows = [row for row in training_photos() if row["dino"] == "1"]
    print("Training DINOv3 on", len(rows), "photos using", DEVICE, flush=True)
    torch.manual_seed(SEED)
    encoder = timm.create_model(DINO, num_classes=0, img_size=384)
    encoder.load_state_dict(load_file(str(CHECKPOINT / "dinov3_pretrained.safetensors")))
    encoder.to(DEVICE)
    head = initial_head(encoder, rows)

    encoder.requires_grad_(False)
    for block in encoder.blocks[-4:]:
        block.requires_grad_(True)
    encoder.norm.requires_grad_(True)

    trainable = [parameter for parameter in encoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": trainable, "lr": 1e-6},
        {"params": head.parameters(), "lr": 1e-4},
    ], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=1e-7)

    loader = training_loader(rows)
    encoder.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for images, labels in loader:
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=USE_BF16):
                logits = head(F.normalize(features(encoder, images.to(DEVICE))))
                loss = F.cross_entropy(logits, labels.to(DEVICE), label_smoothing=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable + list(head.parameters()), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"Epoch {epoch + 1}/{EPOCHS}   loss {total_loss / len(loader):.4f}", flush=True)

    # Skip the frozen layers already in coins.safetensors.
    changed = {"dino.encoder." + name: parameter.detach()
               for name, parameter in encoder.named_parameters() if parameter.requires_grad}
    changed.update(head.state_dict(prefix="dino.head."))
    save_checkpoint("dinov3.safetensors", changed)


if __name__ == "__main__":
    train()
