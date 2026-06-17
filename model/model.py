import torch.nn as nn
import torchvision.models as models


class PneumoniaEfficientNet(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super(PneumoniaEfficientNet, self).__init__()

        # Load EfficientNet-B0 pretrained on ImageNet
        self.model = models.efficientnet_b0(
            weights="IMAGENET1K_V1" if pretrained else None
        )

        # Freeze feature extractor (recommended for small datasets)
        for param in self.model.features.parameters():
            param.requires_grad = False

        # Get input features of classifier
        in_features = self.model.classifier[1].in_features

        # Replace classifier head
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)