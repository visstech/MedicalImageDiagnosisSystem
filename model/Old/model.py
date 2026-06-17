import torch.nn as nn

class PneumoniaCNN(nn.Module):
    def __init__(self):
        super(PneumoniaCNN, self).__init__()

        in_channels = 3
        conv1_out = 32
        conv2_out = 64
        conv3_out = 128
        kernel = 3
        padding = 1

        self.features = nn.Sequential(

            nn.Conv2d(in_channels, conv1_out, kernel, padding=padding),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(conv1_out, conv2_out, kernel, padding=padding),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(conv2_out, conv3_out, kernel, padding=padding),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        flattened = conv3_out * 28 * 28
        hidden = 256
        num_classes = 2

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(flattened, hidden),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))