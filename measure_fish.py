"""Measure a fish in centimetres using a Danish coin in the same photo."""
import argparse
from pathlib import Path

import cv2
from PIL import Image

import test_segmenter_classifier as fish
from coins.classifier.model import DIAMETERS, read_photo
from coins.test_segmenter_classifier import close_up, find_coin, load_models

ROOT = Path(__file__).resolve().parent


def fish_mask(photo):
    segmenter = fish.load_segmenter(ROOT / fish.SEGMENTER_PATH)
    mask = fish.segment_fish(photo, segmenter, fish.SEG_IMAGE_SIZE)

    # Ignore the background (label 0) and stray patches like the tape measure.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    largest = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
    return labels == largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Overhead photo of a horizontal fish and one coin")
    photo = read_photo(parser.parse_args().photo)

    classifier = fish.load_classifier(ROOT / fish.CLASSIFIER_PATH)
    original = fish.classify_fish(photo, *classifier, top_k=1)[0]
    mask = fish_mask(photo)

    # Keep the more confident prediction from the two views.
    isolated = Image.new("RGB", photo.size, "white")
    isolated.paste(photo, mask=Image.fromarray(mask))
    fish_only = fish.classify_fish(isolated, *classifier, top_k=1)[0]
    species, confidence = max(original, fish_only, key=lambda prediction: prediction[1])

    length_px, _, _ = fish.measure_fish(mask)
    print(f"Fish: {species} ({confidence:.1f}%)")
    print(f"Fish length: {length_px:.1f} px")

    coin_segmenter, coin_classifier = load_models(retrained=False)
    try:
        _, ellipse = find_coin(photo, coin_segmenter)
    except ValueError as error:
        print(f"Fish length in cm unavailable. {error}")
        return

    coin, scores = coin_classifier.classify(close_up(photo, ellipse) or photo)
    coin_confidence = scores[coin]
    diameter_px = max(ellipse[1])
    diameter_mm = DIAMETERS[coin]
    mm_per_pixel = diameter_mm / diameter_px
    length_cm = length_px * mm_per_pixel / 10

    print(f"Coin: {coin} ({coin_confidence:.1%})")
    print(f"Coin diameter: {diameter_px:.1f} px ({diameter_mm:g} mm)")
    print(f"Scale: {mm_per_pixel:.4f} mm/px")
    if coin_confidence < 0.70:
        print("Low coin confidence. Check the coin value before using this estimate.")
    print(f"Estimated fish length: {length_cm:.1f} cm")


if __name__ == "__main__":
    main()
