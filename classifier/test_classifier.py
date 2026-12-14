import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


IMAGE_PATH = "herring.jpg"
MODEL_PATH = "checkpoint/best_classifier.pth"
TOP_K = 5


device = "cuda" if torch.cuda.is_available() else "cpu"

# Load checkpoint (contains weights + class names + preprocessing settings)
ckpt = torch.load(MODEL_PATH, map_location=device)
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

image = Image.open(IMAGE_PATH).convert("RGB")
x = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]

top_probs, top_idx = probs.topk(min(TOP_K, len(classes)))

print(f"\nImage: {IMAGE_PATH}")
print(f"Prediction: {classes[top_idx[0]]} ({top_probs[0].item() * 100:.1f}%)\n")
for p, i in zip(top_probs, top_idx):
    print(f"  {classes[i]:<15} {p.item() * 100:5.1f}%")