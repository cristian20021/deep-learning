"""Identify a Danish coin and measure its width in pixels."""
import argparse
import json
from functools import cache
from pathlib import Path

from PIL import Image

if __package__:
    from .classifier.model import CoinClassifier, DEVICE, DIAMETERS, read_photo
    from .segmentation.segment_coin import annotate, close_up, find_coin, load_segmenter
else:
    from classifier.model import CoinClassifier, DEVICE, DIAMETERS, read_photo
    from segmentation.segment_coin import annotate, close_up, find_coin, load_segmenter

EXAMPLE = Path(__file__).resolve().parent / "examples" / "5_kroner.jpg"


@cache
def load_models(retrained):
    return load_segmenter(DEVICE), CoinClassifier(retrained)


def predict(image, *, output=None, details=False, retrained=False):
    """Get the coin value, confidence and width from a file or Pillow image."""
    if output and not isinstance(image, Image.Image) and Path(output).resolve() == Path(image).resolve():
        raise ValueError("Choose a different filename so you don't overwrite the photo.")

    photo = read_photo(image)
    segmenter, classifier = load_models(retrained)
    try:
        rim, ellipse = find_coin(photo, segmenter)
        error = None
    except ValueError as problem:
        # If the rim is unclear, use just the full photo.
        rim, ellipse = None, None
        error = str(problem)

    detail = close_up(photo, ellipse) if ellipse else None
    coin, scores = classifier.classify(photo, detail)
    result = {
        "average_width_px": sum(ellipse[1]) / 2 if ellipse else None,
        "confidence_percent": 100 * scores[coin],
        "denomination": coin,
    }
    if details:
        # Tilt affects the longer diameter less.
        major = max(ellipse[1]) if ellipse else None
        result.update({
            "diameter_px": major,
            "diameter_mm": DIAMETERS[coin],
            "mm_per_pixel": DIAMETERS[coin] / major if major else None,
            "uncertain": ellipse is None or scores[coin] < 0.70,
            "model_top": max(scores, key=scores.get),
            "scores": scores,
            "measurement_error": error,
        })

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        annotate(photo, rim, ellipse, result).save(output, format="PNG")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=EXAMPLE,
                        help="Coin photo (default: 5 kr example)")
    parser.add_argument("--retrained", action="store_true", help="Use the retrained classifiers")
    parser.add_argument("--output", type=Path, help="Draw the rim and diameter on a PNG copy")
    parser.add_argument("--json", action="store_true", help="Show all six scores and the scale in mm per pixel")
    args = parser.parse_args()
    try:
        result = predict(args.image, output=args.output, details=args.json, retrained=args.retrained)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        width = result["average_width_px"]
        print(f"Average width: {width:.1f} px" if width is not None else "Average width: unavailable")
        print(f"Model confidence: {result['confidence_percent']:.1f}%")
        print(f"Coin value: {result['denomination']}")


if __name__ == "__main__":
    main()
