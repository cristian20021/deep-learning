import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision
from torchvision import datasets
import torchvision.transforms as transforms

import matplotlib.pyplot as plt

device = ("cuda" if torch.cuda.is_available() else "cpu")


torch.manual_seed(42)
torch.cuda.manual_seed(42)

print(f"Device: {device}")
PIC_SIZE = 256
transform = transforms.Compose([
    transforms.Resize((PIC_SIZE,PIC_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def load_data(data_augmentation = False):
    transform_original = transforms.Compose([
    transforms.Resize((PIC_SIZE,PIC_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])

    transform_augmented = transforms.Compose([
        transforms.Resize((PIC_SIZE,PIC_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomCrop(PIC_SIZE,padding = 4),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])

    if data_augmentation:
        augmented_train = datasets.ImageFolder(root='fish_split/train', transform=transform_augmented)
        
        train_data = datasets.ImageFolder(root='fish_split/train', transform=transform_original)
        
        train_data = torch.utils.data.ConcatDataset([augmented_train,train_data])
        
    else:
        train_data = datasets.ImageFolder(root='fish_split/train', transform=transform_original)

    test_data = datasets.ImageFolder(root='fish_split/test', transform=transform_original)
    
    
    train_loader = torch.utils.data.DataLoader(train_data,batch_size=32,shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_data,batch_size=32,shuffle=False)
    
    print("Classes:", train_data.classes)
    print("Class mapping:", train_data.class_to_idx)


    return train_loader,test_loader


# print("Training images:", len(train_data))
# print("Testing images:", len(test_data))


class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet,self).__init__()
        self.conv1 = nn.Conv2d(3,32,kernel_size=3,padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3,padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv3 = nn.Conv2d(64,32,kernel_size=3,padding=1)
        # self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(int(PIC_SIZE/4)*int(PIC_SIZE/4)*32 , 32)
        self.fc2 = nn.Linear(32,14)

    def forward(self,x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

cnn = ConvNet().to(device)

loss_cross_ent = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn.parameters(),lr = 0.001)

train_loader,test_loader = load_data(data_augmentation=False)

epochs = 20

for epoch in range(epochs):
    running_loss = 0
    cnn.train()
    for images,labels in train_loader:
        images,labels = images.to(device),labels.to(device)
        optimizer.zero_grad()
        outputs = cnn(images)
        loss = loss_cross_ent(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(train_loader):.4f}")

    correct = 0
    total = 0
    cnn.eval()
    with torch.no_grad():
        
        for images,labels in test_loader:
            labels = labels.to(device)
            outputs = cnn(images.to(device))
            i,predicted = torch.max(outputs.data,1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Accuracy: {100 * correct / total}")


# def imshow(img):
#     img = img/2 + 0.5
#     npimg = img.numpy()
#     plt.imshow(np.transpose(npimg,(1,2,0)))
#     plt.show()

# dataiter = iter(test_loader)
# images, labels = next(dataiter)
# print('Ground Truth', " ".join(str(labels[j].item()) for j in range(5)))
# imshow(torchvision.utils.make_grid(images[:5]))
