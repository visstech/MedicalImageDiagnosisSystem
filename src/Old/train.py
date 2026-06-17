import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_data_loaders
from model import PneumoniaCNN


# =====================================================
# 1. DEVICE CONFIGURATION (GPU / CPU)
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================
# 2. LOAD DATASET
# =====================================================

train_loader, val_loader, test_loader, classes = get_data_loaders(
    data_path="C://ML//MLProject//MedicalImageDiagnosisSystem//data",
    batch_size=32
)

print("Classes:", classes)


# =====================================================
# 3. INITIALIZE MODEL
# =====================================================

model = PneumoniaCNN().to(device)


# =====================================================
# 4. LOSS FUNCTION & OPTIMIZER
# =====================================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# =====================================================
# 5. TRAINING SETTINGS
# =====================================================

num_epochs = 10
best_val_accuracy = 0.0


# =====================================================
# 6. TRAINING LOOP
# =====================================================

for epoch in range(num_epochs):

    print(f"\nEpoch [{epoch+1}/{num_epochs}]")
    print("-" * 40)

    # -------------------------
    # TRAINING PHASE
    # -------------------------
    model.train()

    train_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        # Accuracy calculation
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

    train_accuracy = 100 * correct_train / total_train


    # -------------------------
    # VALIDATION PHASE
    # -------------------------
    model.eval()

    val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_accuracy = 100 * correct_val / total_val


    # =====================================================
    # 7. PRINT RESULTS
    # =====================================================

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_accuracy:.2f}%")


    # =====================================================
    # 8. SAVE BEST MODEL
    # =====================================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "C://ML//MLProject//MedicalImageDiagnosisSystem//models//best_model.pth"
        )

        print("✅ Best model saved!")


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n==============================")
print("Training Completed!")
print("Best Validation Accuracy:", best_val_accuracy)
print("==============================")