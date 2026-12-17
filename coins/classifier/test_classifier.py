"""Identify the coin from the full photo."""
import argparse
from pathlib import Path

if __package__:
    from .model import CoinClassifier, read_photo
else:
    from model import CoinClassifier, read_photo

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "5_kroner.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=EXAMPLE,
                        help="Coin photo (default: 5 kr example)")
    parser.add_argument("--retrained", action="store_true", help="Use the retrained classifiers")
    args = parser.parse_args()

    photo = read_photo(args.image)
    classifier = CoinClassifier(args.retrained)
    coin, scores = classifier.classify(photo)
    print("Predicted coin:", coin)
    for coin in sorted(scores, key=scores.get, reverse=True):
        print(f"{coin:12} {scores[coin]:6.1%}")


if __name__ == "__main__":
    main()
