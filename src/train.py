import torch
import torch.nn as nn
import torch.optim as optim

import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from model.model import PneumoniaEfficientNet

from dataset import get_data_loaders


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_data_loaders(
    data_path="C://ML//MLProject//MedicalImageDiagnosisSystem///data",
    batch_size=32
)

model = PneumoniaEfficientNet(num_classes=2).to(device)

criterion = nn.CrossEntropyLoss()

# Train ONLY classifier layers
optimizer = optim.Adam(
    model.model.classifier.parameters(),
    lr=0.0001
)

num_epochs = 10
best_acc = 0.0


for epoch in range(num_epochs):

    # ================= TRAIN =================
    model.train()

    train_loss, correct, total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total

    # ================= VALIDATION =================
    model.eval()

    val_correct, val_total = 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_acc = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"Train Accuracy: {train_acc:.2f}% | Val Accuracy: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "C://ML//MLProject//MedicalImageDiagnosisSystem//models/best_model.pth")
        print("✅ Best model saved")

print("Training Completed! Best Accuracy:", best_acc)