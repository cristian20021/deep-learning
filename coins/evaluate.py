"""Test coin recognition and measurement on the photos in test.csv."""
import argparse
import csv
from statistics import mean

from classifier.model import ROOT, CLASSES, LABELS
from test_segmenter_classifier import predict

DATA = ROOT / "coins"


def print_results(results):
    print("Coin         Correct   Accuracy   Confidence   Measured")
    for coin in [*LABELS, "Overall"]:
        rows = results if coin == "Overall" else [r for r in results if r["actual"] == coin]
        correct = sum(row["correct"] for row in rows)
        confidence = mean(row["confidence_percent"] for row in rows)
        measured = sum(row["average_width_px"] is not None for row in rows)
        print(f"{coin:12} {correct:3}/{len(rows):<3} {correct/len(rows):9.1%}"
              f" {confidence:10.1f}% {measured:7}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrained", action="store_true", help="Use the retrained classifiers")
    args = parser.parse_args()
    with (DATA / "test.csv").open(encoding="utf-8") as file:
        photos = list(csv.DictReader(file))

    results = []
    for index, row in enumerate(photos, start=1):
        actual = LABELS[CLASSES.index(row["coin"])]
        prediction = predict(DATA / row["file"], retrained=args.retrained)
        correct = prediction["denomination"] == actual
        results.append({"file": row["file"], "actual": actual, "correct": correct, **prediction})
        if index % 20 == 0:
            print(f"{index}/{len(photos)} photos checked", flush=True)

    filename = "retrained_results.csv" if args.retrained else "results.csv"
    with (ROOT.parent / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print_results(results)


if __name__ == "__main__":
    main()
