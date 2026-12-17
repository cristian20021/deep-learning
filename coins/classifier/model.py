"""Identify Danish coins with DINOv3 and SigLIP2."""
from pathlib import Path

import timm
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode, functional as transforms

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoint"
DINO = "vit_base_patch16_dinov3.lvd1689m"
SIGLIP = "vit_so400m_patch16_siglip_384.v2_webli"
CLASSES = ["50_ore", "1_krone", "2_kroner", "5_kroner", "10_kroner", "20_kroner"]

# Both models use this class order.
DIAMETERS = {"50 øre": 21.5, "1 krone": 20.25, "2 kroner": 24.5,
             "5 kroner": 28.5, "10 kroner": 23.35, "20 kroner": 27.0}
LABELS = list(DIAMETERS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_photo(source):
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    with Image.open(source) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


def prepare(image, margin=1.15):
    # Padding keeps the coin round when we resize the photo.
    image = ImageOps.autocontrast(image, cutoff=1, preserve_tone=True)
    side = round(max(image.size) * margin)
    frame = Image.new("RGB", (side, side), (245, 245, 245))
    frame.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return frame


def model_input(frame, mean, std, interpolation):
    resized = transforms.resize(frame, [384, 384], interpolation=interpolation)
    tensor = transforms.normalize(transforms.to_tensor(resized), mean, std)
    return tensor.unsqueeze(0).to(DEVICE)


class CoinClassifier:
    def __init__(self, retrained=False):
        weights = load_file(str(CHECKPOINT / "coins.safetensors"))
        if retrained:
            # Training saves only the layers that changed.
            for name in ("dinov3.safetensors", "siglip_head.safetensors"):
                weights.update(load_file(str(CHECKPOINT / "retrained" / name)))

        # The prefix tells us which weights belong to each model.
        def restore(model, prefix):
            parameters = {key.removeprefix(prefix): value for key, value in weights.items()
                          if key.startswith(prefix)}
            model.load_state_dict(parameters)
            return model.to(DEVICE).eval()

        dino = timm.create_model(DINO, num_classes=0, img_size=384)
        siglip = timm.create_model(SIGLIP, num_classes=0, global_pool="")
        self.dino = restore(dino, "dino.encoder.")
        self.dino_head = restore(nn.Linear(1536, len(LABELS)), "dino.head.")
        self.siglip = restore(siglip, "siglip.")
        self.mean = weights["mean"].to(DEVICE)
        self.siglip_head = weights["classifier"].to(DEVICE)

    def dino_scores(self, frame):
        image = model_input(frame, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225],
                            InterpolationMode.BILINEAR)
        tokens = self.dino.forward_features(image)
        # The classifier uses both the class token and the mean of the patch tokens.
        patches = tokens[:, self.dino.num_prefix_tokens:]
        features = torch.cat([tokens[:, 0], patches.mean(dim=1)], dim=1)
        logits = self.dino_head(F.normalize(features))
        return logits.softmax(dim=1)[0]

    def siglip_scores(self, frame):
        image = model_input(frame, [0.5] * 3, [0.5] * 3, InterpolationMode.BICUBIC)
        features = self.siglip.forward_features(image).mean(dim=1)
        centered = F.normalize(features) - self.mean
        # The last row holds the bias.
        logits = centered @ self.siglip_head[:-1] + self.siglip_head[-1]
        return (logits / 0.25).softmax(dim=1)[0]

    def combined_scores(self, frame):
        return (self.dino_scores(frame) + self.siglip_scores(frame)) / 2

    def choose_coin(self, scores, frame):
        best, second = sorted(scores, key=scores.get, reverse=True)[:2]
        # If 2 kr leads, only switch to 5 kr when both models agree in greyscale.
        if second == "5 kroner" and scores[best] - scores[second] <= 0.20:
            if best == "1 krone":
                return second
            if best == "2 kroner":
                gray = ImageOps.grayscale(frame).convert("RGB")
                votes = [self.dino_scores(gray), self.siglip_scores(gray)]
                if all(LABELS[int(vote.argmax())] == second for vote in votes):
                    return second
        return best

    @torch.inference_mode()
    def classify(self, photo, detail=None):
        frame = prepare(photo)
        scores = self.combined_scores(frame)
        first_guess = LABELS[int(scores.argmax())]

        if detail is not None:
            scores = (scores + 3 * self.combined_scores(prepare(detail))) / 4
        elif first_guess in ("10 kroner", "20 kroner"):
            gray = ImageOps.grayscale(frame).convert("RGB")
            scores = (scores + self.siglip_scores(gray)) / 2
        elif first_guess in ("1 krone", "2 kroner", "5 kroner"):
            tighter = prepare(photo, margin=1.05)
            scores = (2 * scores + self.siglip_scores(tighter)) / 3

        scores = dict(zip(LABELS, scores.tolist()))
        return self.choose_coin(scores, frame), scores
