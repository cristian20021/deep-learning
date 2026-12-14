import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torchvision import datasets, models, transforms

cudnn.benchmark = True

DATA_DIR = "fish_split"
SAVE_PATH = "checkpoint/best_classifier.pth"
PIC_SIZE = 224
EPOCHS = 20
BATCH_SIZE = 32
DATA_AUGMENTATION = False
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

device = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(num_classes):
    cnn = models.resnet18(weights="IMAGENET1K_V1")
    cnn.fc = nn.Linear(cnn.fc.in_features, num_classes)

    for param in cnn.parameters():
        param.requires_grad = False
    for param in cnn.layer4.parameters():
        param.requires_grad = True
    for param in cnn.fc.parameters():
        param.requires_grad = True

    return cnn.to(device)


def load_data(data_augmentation=False):
    transform_original = transforms.Compose([
        transforms.Resize((PIC_SIZE, PIC_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    transform_augmented = transforms.Compose([
        transforms.Resize((PIC_SIZE, PIC_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomCrop(PIC_SIZE, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_dir = f"{DATA_DIR}/train"
    test_dir = f"{DATA_DIR}/test"

    original_train = datasets.ImageFolder(train_dir, transform=transform_original)
    if data_augmentation:
        augmented_train = datasets.ImageFolder(train_dir, transform=transform_augmented)
        train_data = torch.utils.data.ConcatDataset([augmented_train, original_train])
    else:
        train_data = original_train

    test_data = datasets.ImageFolder(test_dir, transform=transform_original)

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, test_loader, original_train.classes


def main():
    train_loader, test_loader, classes = load_data(DATA_AUGMENTATION)
    print("Classes:", classes)

    cnn = build_model(len(classes))
    loss_cross_ent = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {"params": cnn.layer4.parameters(), "lr": 0.00001},
        {"params": cnn.fc.parameters(), "lr": 0.0001},
    ])

    best_acc = 0.0

    for epoch in range(EPOCHS):
        running_loss = 0.0
        cnn.train()
        # keep frozen layers in eval mode 
        for m in (cnn.conv1, cnn.bn1, cnn.layer1, cnn.layer2, cnn.layer3):
            m.eval()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn(images)
            loss = loss_cross_ent(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        correct, total = 0, 0
        cnn.eval()
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(cnn(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = 100 * correct / total

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {running_loss / len(train_loader):.4f}, "
              f"Accuracy: {acc:.2f}%")

        # save the best model so far
        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model_state_dict": cnn.state_dict(),
                "classes": classes,
                "pic_size": PIC_SIZE,
                "mean": MEAN,
                "std": STD,
                "accuracy": acc,
                "epoch": epoch + 1,
            }, SAVE_PATH)
            print(f"  -> saved new best model ({acc:.2f}%) to {SAVE_PATH}")

    print(f"Done. Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__": 
    main()