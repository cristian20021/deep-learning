"""Estimate fish length using a Danish coin and check the project's catch rules."""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import test_segmenter_classifier as fish
from coins.classifier.model import DIAMETERS, read_photo
from coins.test_segmenter_classifier import close_up, find_coin, load_models

ROOT = Path(__file__).resolve().parent

MINIMUM_CM = {
    "bream": 0, "brook trout": 0, "garfish": 0, "rainbow trout": 0, "roach": 0, "sturgeon": 0,
    "brown trout": 30, "cod": 30, "herring": 18, "lake trout": 40,
    "mackerel": 20, "perch": 20, "pike": 60,
}


def keep_decision(species, length_cm=None):
    if species == "eel":
        return "Do not keep"
    minimum = MINIMUM_CM.get(species)
    if minimum == 0:
        return "Keep (no minimum)"
    if minimum is None or length_cm is None:
        return "Unknown"
    return "Keep" if length_cm >= minimum else "Do not keep"


def fish_mask(photo):
    segmenter = fish.load_segmenter(ROOT / fish.SEGMENTER_PATH)
    mask = fish.segment_fish(photo, segmenter, fish.SEG_IMAGE_SIZE)

    # Ignore the background (label 0) and stray patches like the tape measure.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if len(stats) == 1:
        raise ValueError("No fish detected.")
    largest = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
    return labels == largest


def plot_results(photo, mask, measurement, prediction, ellipse, caption, output, length_cm=None):
    length, left, right = measurement
    species, confidence = prediction
    overlay = np.array(photo)
    overlay[mask] = 0.5 * overlay[mask] + [0, 127.5, 0]
    if ellipse is not None:
        cv2.ellipse(overlay, ellipse, (255, 215, 0), max(2, photo.width // 350), cv2.LINE_AA)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(photo)
    axes[0].set_title(f"{species} ({confidence:.1f}%)")
    axes[1].imshow(mask, cmap="gray", interpolation="nearest")
    axes[1].set_title("Predicted Fish Mask")
    axes[2].imshow(overlay)
    axes[2].set_title(f"Length: {length:.1f} px")
    for ax in axes[1:]:
        ax.plot([left[0], right[0]], [left[1], right[1]], "ro-", linewidth=2, markersize=5)
    for ax in axes:
        ax.axis("off")

    decision = f"Project rules: {keep_decision(species, length_cm)}"
    print(f"{species.title()} ({confidence:.1f}%) | {length:.1f} px")
    print(f"{caption} | {decision}")
    axes[1].text(0.5, -0.05, f"{caption}   ·   {decision}",
                 transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=12)
    fig.subplots_adjust(wspace=0.025, left=0.01, right=0.99, bottom=0.17)
    if output:
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Overhead photo of a horizontal fish and one coin")
    parser.add_argument("--output", type=Path, help="Save the plot instead of opening a window")
    args = parser.parse_args()
    if args.output and args.output.resolve() == args.photo.resolve():
        parser.error("Choose a different output file to keep the original photo.")
    photo = read_photo(args.photo)

    classifier = fish.load_classifier(ROOT / fish.CLASSIFIER_PATH)
    original = fish.classify_fish(photo, *classifier, top_k=1)[0]
    mask = fish_mask(photo)

    # Keep the more confident prediction from the two views.
    isolated = Image.new("RGB", photo.size, "white")
    isolated.paste(photo, mask=Image.fromarray(mask))
    fish_only = fish.classify_fish(isolated, *classifier, top_k=1)[0]
    prediction = max(original, fish_only, key=lambda prediction: prediction[1])
    measurement = fish.measure_fish(mask)

    coin_segmenter, coin_classifier = load_models(retrained=False)
    try:
        _, ellipse = find_coin(photo, coin_segmenter)
    except ValueError as error:
        plot_results(photo, mask, measurement, prediction, None, str(error), args.output)
        return

    coin, scores = coin_classifier.classify(close_up(photo, ellipse) or photo)
    diameter_px = max(ellipse[1])
    length_cm = measurement[0] * DIAMETERS[coin] / diameter_px / 10
    caption = f"{length_cm:.1f} cm | {coin} ({scores[coin]:.1%}, {diameter_px:.1f} px)"
    if scores[coin] < 0.70:
        caption += " | Check coin"
    plot_results(photo, mask, measurement, prediction, ellipse, caption, args.output, length_cm)


if __name__ == "__main__":
    main()
