
import os
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

import segmentation_models_pytorch as smp

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


# config

DATASET_DIR = Path(
    r"fish-dataset-segmented"
)



# hyperparameters chosen using grid search
IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 1e-4

SEED = 42 # for recreation purposes

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device used:", device)


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



# map the masks to the images
def find_image_mask_pairs(root_dir):

    samples = []

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    for species_dir in sorted(root_dir.iterdir()):
        if not species_dir.is_dir():
            continue

        image_dir = species_dir / "images"
        mask_dir = species_dir / "masks"

        if not image_dir.exists() or not mask_dir.exists():
            continue
        # create mask lookup by filename
        mask_files = [
            p for p in mask_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]
        mask_by_name = {
            p.name.lower(): p for p in mask_files
        }

        mask_by_stem = {}
        for p in mask_files:
            mask_by_stem.setdefault(p.stem.lower(), []).append(p)

        species_count = 0
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in extensions:
                continue

            # try exact filename
            mask_path = mask_by_name.get(image_path.name.lower())

            # try matching filename without extension
            if mask_path is None:

                candidates = mask_by_stem.get(
                    image_path.stem.lower(), []
                )

                if len(candidates) == 1:
                    mask_path = candidates[0]

            if mask_path is not None:

                samples.append(
                    (image_path, mask_path, species_dir.name)
                )

                species_count += 1


    return samples


all_samples = find_image_mask_pairs(DATASET_DIR)



class FishSegmentationDataset(Dataset):

    def __init__(
        self,
        samples,
        augment=False,
        size=256
    ):

        self.samples = samples
        self.augment = augment
        self.size = size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        image_path, mask_path, species = self.samples[idx]


        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = TF.resize(
            image,
            [self.size, self.size],
            interpolation=InterpolationMode.BILINEAR
        )
        mask = TF.resize(
            mask,
            [self.size, self.size],
            interpolation=InterpolationMode.NEAREST
        )

        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)

        mask = (mask > 0.5).float()

        if self.augment:

            # horizontal flip
            if random.random() > 0.5:

                image = TF.hflip(image)
                mask = TF.hflip(mask)

            # vertical flip
            if random.random() > 0.5:

                image = TF.vflip(image)
                mask = TF.vflip(mask)

            # random rotation
            if random.random() > 0.5:

                angle = random.uniform(-20, 20)

                image = TF.rotate(
                    image,
                    angle,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0
                )

                mask = TF.rotate(
                    mask,
                    angle,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0
                )
        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        return image, mask




# Shuffle indices
generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(all_samples),
    generator=generator
).tolist()

n = len(indices)

train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_indices = indices[:train_end]
val_indices = indices[train_end:val_end]
test_indices = indices[val_end:]

# Create separate datasets
train_samples = [all_samples[i] for i in train_indices]
val_samples = [all_samples[i] for i in val_indices]
test_samples = [all_samples[i] for i in test_indices]

train_dataset = FishSegmentationDataset(
    train_samples,
    augment=True,
    size=IMAGE_SIZE
)

val_dataset = FishSegmentationDataset(
    val_samples,
    augment=False,
    size=IMAGE_SIZE
)

test_dataset = FishSegmentationDataset(
    test_samples,
    augment=False,
    size=IMAGE_SIZE
)

print("\nDataset split:")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)



model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
    activation=None
)

model = model.to(device)

print("\nU-Net model initialized.")




bce_loss = nn.BCEWithLogitsLoss()


def dice_loss(logits, targets, smooth=1e-6):

    probs = torch.sigmoid(logits)

    probs = probs.flatten(1)
    targets = targets.flatten(1)

    intersection = (probs * targets).sum(dim=1)

    dice = (
        2.0 * intersection + smooth
    ) / (
        probs.sum(dim=1) + targets.sum(dim=1) + smooth
    )

    return 1 - dice.mean()


def combined_loss(logits, targets):

    loss_bce = bce_loss(logits, targets)

    loss_dice = dice_loss(logits, targets)

    return 0.5 * loss_bce + 0.5 * loss_dice




def calculate_metrics(logits, targets, threshold=0.5):

    predictions = torch.sigmoid(logits) > threshold
    targets = targets > 0.5

    predictions = predictions.float()
    targets = targets.float()

    intersection = (predictions * targets).sum()

    dice = (
        2 * intersection + 1e-6
    ) / (
        predictions.sum() + targets.sum() + 1e-6
    )

    union = (
        predictions.sum()
        + targets.sum()
        - intersection
    )

    iou = (
        intersection + 1e-6
    ) / (
        union + 1e-6
    )

    return dice.item(), iou.item()




optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=4
)

best_val_dice = 0.0

history = {
    "train_loss": [],
    "val_loss": [],
    "val_dice": [],
    "val_iou": []
}



for epoch in range(EPOCHS):


    model.train()

    train_loss = 0.0


    for images, masks in train_loader:

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = combined_loss(outputs, masks)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    model.eval()

    val_loss = 0.0
    dice_total = 0.0
    iou_total = 0.0

    batches = 0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            loss = combined_loss(outputs, masks)

            dice, iou = calculate_metrics(
                outputs,
                masks
            )

            val_loss += loss.item()
            dice_total += dice
            iou_total += iou

            batches += 1

    val_loss /= batches
    val_dice = dice_total / batches
    val_iou = iou_total / batches

    # Update learning rate
    scheduler.step(val_dice)

    # Save history
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_dice"].append(val_dice)
    history["val_iou"].append(val_iou)

    print(
        f"Epoch  [{epoch+1}/{EPOCHS}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, Val IoU: {val_iou:.4f}"
    
    
    )



    if val_dice > best_val_dice:

        best_val_dice = val_dice

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou
            },
             "checkpoint/best_segmentation.pth"
        )

        print(f" -> saved new best model {val_iou:.4f} to checkpoint/best_segmentation.pth")


print("\nTraining completed.")
print("Best validation Dice:", best_val_dice)




fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history["train_loss"], label="Training Loss")
axes[0].plot(history["val_loss"], label="Validation Loss")

axes[0].set_title("Training and Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid()

axes[1].plot(history["val_dice"], label="Validation Dice")
axes[1].plot(history["val_iou"], label="Validation IoU")

axes[1].set_title("Validation Metrics")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()




checkpoint = torch.load(
     "checkpoint/best_segmentation.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(
    f"\nLoaded best model from epoch {checkpoint['epoch']}"
)




test_loss = 0.0
test_dice = 0.0
test_iou = 0.0

batches = 0

with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        loss = combined_loss(outputs, masks)

        dice, iou = calculate_metrics(
            outputs,
            masks
        )

        test_loss += loss.item()
        test_dice += dice
        test_iou += iou

        batches += 1

test_loss /= batches
test_dice /= batches
test_iou /= batches

print("\nTEST RESULTS")
print("----------------------------")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Dice: {test_dice:.4f}")
print(f"Test IoU:  {test_iou:.4f}")




images, masks = next(iter(test_loader))

images_device = images.to(device)

with torch.no_grad():

    outputs = model(images_device)

    predictions = torch.sigmoid(outputs) > 0.5

images = images.cpu()
masks = masks.cpu()
predictions = predictions.cpu()

# Reverse ImageNet normalization
mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)

num_images = min(3, len(images))

fig, axes = plt.subplots(
    num_images,
    3,
    figsize=(15, 5 * num_images)
)

if num_images == 1:
    axes = np.expand_dims(axes, axis=0)

for i in range(num_images):

    # Recover original image colors
    image = (
        images[i] * std + mean
    ).permute(1, 2, 0).numpy()

    image = np.clip(image, 0, 1)

    gt_mask = masks[i, 0].numpy() > 0.5

    pred_mask = predictions[i, 0].numpy()

    # Ground truth overlay (red)
    gt_overlay = image.copy()

    gt_overlay[gt_mask] = (
        0.5 * gt_overlay[gt_mask]
        + 0.5 * np.array([1, 0, 0])
    )

    # Prediction overlay (green)
    pred_overlay = image.copy()

    pred_overlay[pred_mask] = (
        0.5 * pred_overlay[pred_mask]
        + 0.5 * np.array([0, 1, 0])
    )

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Original Image")

    axes[i, 1].imshow(gt_overlay)
    axes[i, 1].set_title("Ground Truth (Red)")

    axes[i, 2].imshow(pred_overlay)
    axes[i, 2].set_title("Prediction (Green)")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.show()

print("\nEverything completed successfully!")
