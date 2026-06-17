from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_data_loaders(data_path, batch_size=32):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),

        transforms.ToTensor(),

        # ImageNet normalization (IMPORTANT for EfficientNet)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = datasets.ImageFolder(f"{data_path}/train", transform=transform)
    val_dataset = datasets.ImageFolder(f"{data_path}/val", transform=transform)
    test_dataset = datasets.ImageFolder(f"{data_path}/test", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, val_loader, test_loader, train_dataset.classes