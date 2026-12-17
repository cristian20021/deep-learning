"""Draw the rim and diameter on a copy of the photo."""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

if __package__:
    from .segment_coin import annotate, find_coin, load_segmenter
else:
    from segment_coin import annotate, find_coin, load_segmenter

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "5_kroner.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=EXAMPLE,
                        help="Coin photo (default: 5 kr example)")
    parser.add_argument("--output", type=Path, default=Path("rim.png"),
                        help="Save the marked photo here (default: rim.png)")
    args = parser.parse_args()
    if args.image.resolve() == args.output.resolve():
        parser.error("Choose a different filename so you don't overwrite the photo.")

    with Image.open(args.image) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    segmenter = load_segmenter(device)
    try:
        rim, ellipse = find_coin(photo, segmenter)
    except ValueError as error:
        parser.error(str(error))

    width = sum(ellipse[1]) / 2
    print(f"Average width: {width:.1f} px")
    overlay = annotate(photo, rim, ellipse, {"average_width_px": width})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(args.output, format="PNG")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
