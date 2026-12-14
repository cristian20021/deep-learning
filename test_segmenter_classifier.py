import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import functional as TF


IMAGE_PATH = "herring.jpg"  # change it with the one you would like to test
CLASSIFIER_PATH = "classifier/checkpoint/best_classifier.pth"
SEGMENTER_PATH = "segmentation/checkpoint/best_segmentation.pth"
TOP_K = 5
SEG_IMAGE_SIZE = 256


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def load_classifier(path):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((ckpt["pic_size"], ckpt["pic_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, classes, transform


def load_segmenter(path):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()



def classify_fish(original, model, classes, transform, top_k=3):
    x = transform(original).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top_probs, top_idx = probs.topk(min(top_k, len(classes)))
    return [(classes[i], p.item() * 100) for p, i in zip(top_probs, top_idx)]



def segment_fish(original, model, image_size=256):
    image = original.resize((image_size, image_size), Image.Resampling.BILINEAR)

    image_tensor = TF.to_tensor(image)
    image_tensor = TF.normalize(
        image_tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        prediction = (torch.sigmoid(output) > 0.5).float()

    mask = prediction[0, 0].cpu().numpy()

    # resize mask back to original image dimensions
    mask_image = Image.fromarray((mask * 255).astype(np.uint8))
    mask_image = mask_image.resize(original.size, Image.Resampling.NEAREST)
    return np.array(mask_image) > 127


def measure_fish(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None

    left_x, right_x = int(xs.min()), int(xs.max())
    left_y = int(np.median(ys[xs == left_x]))
    right_y = int(np.median(ys[xs == right_x]))

    length = float(np.hypot(right_x - left_x, right_y - left_y))
    return length, (left_x, left_y), (right_x, right_y)


def show_results(original, mask, measurement, predictions):
    original_np = np.array(original)

    overlay = original_np.copy()
    overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)

    best_name, best_conf = predictions[0]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original_np)
    axes[0].set_title(f"{best_name} ({best_conf:.1f}%)")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Predicted Fish Mask")

    if measurement is not None:
        length, (lx, ly), (rx, ry) = measurement
        axes[2].set_title(f"Length: {length:.1f} px")
        for ax in (axes[1], axes[2]):
            ax.plot([lx, rx], [ly, ry], color="red", linewidth=2, marker="o", markersize=5)
    else:
        axes[2].set_title("No fish detected")

    axes[2].imshow(overlay)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()



def main():
    classifier, classes, transform = load_classifier(CLASSIFIER_PATH)
    segmenter = load_segmenter(SEGMENTER_PATH)

    original = Image.open(IMAGE_PATH).convert("RGB")

    # species
    predictions = classify_fish(original, classifier, classes, transform, TOP_K)
    print(f"\nImage: {IMAGE_PATH}")
    print(f"Prediction: {predictions[0][0]} ({predictions[0][1]:.1f}%)\n")
    for name, conf in predictions:
        print(f"  {name:<15} {conf:5.1f}%")

    # segmentation + length
    mask = segment_fish(original, segmenter, SEG_IMAGE_SIZE)
    measurement = measure_fish(mask)

    if measurement is not None:
        length, left, right = measurement
        print(f"\nLeftmost point:  {left}")
        print(f"Rightmost point: {right}")
        print(f"Pixel distance:  {length:.2f} pixels")
    else:
        print("\nNo fish detected.")

    show_results(original, mask, measurement, predictions)
    return predictions, mask, measurement


if __name__ == "__main__":
    predictions, mask, measurement = main()