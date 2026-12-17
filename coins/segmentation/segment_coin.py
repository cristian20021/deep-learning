"""Find the coin’s rim and draw its diameter."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def load_segmenter(device):
    weights = Path(__file__).resolve().parent / "checkpoint" / "sam_vit_b_01ec64.pth"
    model = sam_model_registry["vit_b"](checkpoint=weights)
    return SamAutomaticMaskGenerator(
        model.to(device).eval(),
        points_per_side=16,
        points_per_batch=16,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.90,
    )


def fit_rim(mask):
    # Follow the outer rim so the centre hole doesn’t affect the measurement.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rim = max(contours, key=cv2.contourArea, default=None)
    if rim is None or len(rim) < 5:
        return None

    area = cv2.contourArea(rim)
    if not 0.0005 <= area / mask.size <= 0.90:
        return None

    height, width = mask.shape
    x, y, w, h = cv2.boundingRect(rim)
    if x == 0 or y == 0 or x + w == width or y + h == height:
        # When the rim is cut off, the Ø in ØRE can look like a tiny coin.
        if area > 0.4 * mask.size and min(w, h) > 0.8 * max(w, h):
            raise ValueError("The coin touches the edge of the photo. Leave some space around it.")
        return None

    ellipse = cv2.fitEllipse(rim)
    minor, major = sorted(ellipse[1])
    if major < 24 or minor / major < 0.55:
        return None

    # Check how much the ellipse overlaps the filled outline.
    outline = np.zeros(mask.shape, dtype=np.uint8)
    oval = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(outline, [rim], -1, 1, -1)
    cv2.ellipse(oval, ellipse, 1, -1)
    overlap = (outline & oval).sum() / (outline | oval).sum()
    if overlap < 0.88:
        return None
    return rim, overlap


def find_coin(photo, segmenter):
    image = photo
    if max(photo.size) > 1024:
        image = ImageOps.contain(photo, (1024, 1024), method=Image.Resampling.LANCZOS)
    width, height = image.size

    # A border helps SAM separate close-up coins from the background.
    padding = 0
    if max(photo.size) <= 1024 or min(image.size) > 0.85 * max(image.size):
        padding = round(0.18 * max(image.size))
        image = ImageOps.autocontrast(image, cutoff=1, preserve_tone=True)
    pixels = cv2.copyMakeBorder(np.asarray(image), padding, padding, padding, padding,
                                cv2.BORDER_REPLICATE)

    candidates = []
    for proposal in segmenter.generate(pixels):
        mask = proposal["segmentation"][padding:padding + height, padding:padding + width]
        candidate = fit_rim(mask.astype(np.uint8))
        if candidate is not None:
            candidates.append(candidate)

    # Ignore holes and rings inside a larger rim.
    candidates.sort(key=lambda item: cv2.contourArea(item[0]), reverse=True)
    outer_rims = []
    for rim, overlap in candidates:
        center = cv2.fitEllipse(rim)[0]
        if not any(cv2.pointPolygonTest(other, center, False) >= 0 for other, _ in outer_rims):
            outer_rims.append((rim, overlap))

    if not outer_rims:
        raise ValueError("Could not find the whole rim. Try a photo with space around the coin.")
    outer_rims.sort(key=lambda item: item[1], reverse=True)
    if len(outer_rims) > 1 and outer_rims[0][1] - outer_rims[1][1] < 0.025:
        raise ValueError("Several objects look like coins. Move closer to just one.")

    # Convert the outline back to the original image size.
    rim = outer_rims[0][0]
    scale = np.array(photo.size) / image.size
    original_rim = ((rim + 0.5) * scale - 0.5).astype(np.float32)
    return np.rint(original_rim).astype(np.int32), cv2.fitEllipse(original_rim)


def close_up(photo, ellipse):
    (x, y), diameters, _ = ellipse
    if sum(diameters) / 2 >= max(photo.size) / 2:
        return None
    radius = 0.55 * max(diameters)
    return photo.crop((round(x - radius), round(y - radius), round(x + radius), round(y + radius)))


def annotate(photo, rim, ellipse, result):
    image = np.array(photo)
    yellow = (255, 210, 0)
    label = result.get("denomination", "").replace("50 øre", "0.50 kr")
    if ellipse is None:
        label += "   width unavailable"
    else:
        center, axes, angle = ellipse
        # Draw the longer diameter and label the average width.
        if axes[1] > axes[0]:
            angle += 90
        angle = np.deg2rad(angle)
        offset = max(axes) / 2 * np.array([np.cos(angle), np.sin(angle)])
        start, end = np.rint([center - offset, center + offset]).astype(int)
        stroke = max(1, round(min(axes) / 100))
        cv2.drawContours(image, [rim], -1, yellow, stroke, cv2.LINE_AA)
        for a, b in [(start, end), (end, start)]:
            cv2.arrowedLine(image, tuple(a), tuple(b), yellow, stroke, cv2.LINE_AA, tipLength=0.1)
        label += f"   {result['average_width_px']:.1f} px avg"

    if "confidence_percent" in result:
        label += f"   {result['confidence_percent']:.1f}%"
    label = label.strip()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(1.5, photo.width / 800)
    thickness = max(1, round(2 * scale))
    (width, height), baseline = cv2.getTextSize(label, font, scale, thickness)
    cv2.rectangle(image, (0, 0), (width + 16, height + baseline + 12), (20, 25, 30), -1)
    cv2.putText(image, label, (8, height + 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return Image.fromarray(image)
