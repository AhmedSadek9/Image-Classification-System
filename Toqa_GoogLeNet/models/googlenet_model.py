
import torch
import torch.nn as nn
from torchvision.models import googlenet, GoogLeNet_Weights

NUM_CLASSES = 104


def build_googlenet(num_classes=NUM_CLASSES):
    weights = GoogLeNet_Weights.IMAGENET1K_V1

    model = googlenet(
        weights=weights,
        aux_logits=True
    )

    # Replace the main classifier
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Replace auxiliary classifiers
    model.aux1.fc2 = nn.Linear(
        model.aux1.fc2.in_features, num_classes
    )
    model.aux2.fc2 = nn.Linear(
        model.aux2.fc2.in_features, num_classes
    )

    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_googlenet().to(device)
    model.eval()

    print("GoogLeNet loaded successfully!")
    print("Device:", device)
    print("Number of classes:", NUM_CLASSES)

    dummy_input = torch.randn(2, 3, 224, 224).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    # Handle torchvision output format
    logits = output.logits if hasattr(output, "logits") else output

    print("Output shape:", logits.shape)
    print("Main classifier:", model.fc)
    print("Auxiliary classifiers enabled:", model.aux_logits)
