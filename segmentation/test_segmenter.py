from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from torchvision.transforms import functional as TF

TEST_IMAGE = "herring.jpg" # change ot woith your image
IMAGE_SIZE = 256

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
)

checkpoint = torch.load(
    "checkpoint/best_segmentation.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()


def predict_fish(image_path, model, device, image_size=256):

    original = Image.open(image_path).convert("RGB")

    image = original.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR
    )

    image_tensor = TF.to_tensor(image)

    image_tensor = TF.normalize(
        image_tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    image_tensor = image_tensor.unsqueeze(0).to(device)


    model.eval()

    with torch.no_grad():
        output = model(image_tensor)
        prediction = torch.sigmoid(output)
        prediction = (prediction > 0.5).float()

    mask = prediction[0, 0].cpu().numpy()

    # Resize mask to original image dimensions
    mask_image = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    mask_image = mask_image.resize(
        original.size,
        Image.Resampling.NEAREST
    )

    mask = np.array(mask_image) > 127



    ys, xs = np.where(mask)

    if len(xs) > 0:

        left_x = xs.min()
        right_x = xs.max()

        left_y = int(np.median(ys[xs == left_x]))
        right_y = int(np.median(ys[xs == right_x]))

        # calculate Euclidean distance
        fish_length = np.sqrt(
            (right_x - left_x)**2 +
            (right_y - left_y)**2
        )

        print(f"Leftmost point: ({left_x}, {left_y})")
        print(f"Rightmost point: ({right_x}, {right_y})")
        print(f"Pixel distance: {fish_length:.2f} pixels")

    else:
        fish_length = 0
        print("No fish detected.")


    original_np = np.array(original)

    overlay = original_np.copy()

    overlay[mask] = (
        0.5 * overlay[mask] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)


    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original_np)
    axes[0].set_title("Original Image")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Predicted Fish Mask")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Fish Segmentation | Length: {fish_length:.1f} px"
    )

    # draw line on mask and overlay
    if len(xs) > 0:

        for ax in [axes[1], axes[2]]:

            ax.plot(
                [left_x, right_x],
                [left_y, right_y],
                color="red",
                linewidth=2,
                marker="o",
                markersize=5
            )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    return mask, fish_length


predicted_mask, fish_length = predict_fish(
    TEST_IMAGE,
    model,
    device,
    IMAGE_SIZE
)