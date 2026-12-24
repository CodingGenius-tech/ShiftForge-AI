
"""ResNet-18 backbone for ShiftForge AI classification experiments."""

import torch
import torch.nn as nn
from torchvision.models import resnet18


NUM_CLASSES = 7


def build_resnet18(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
) -> nn.Module:
    """Build a ResNet-18 classifier.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet pretrained weights.

    Returns:
        Configured ResNet-18 classification model.
    """
    if not isinstance(num_classes, int) or isinstance(num_classes, bool):
        raise TypeError("num_classes must be an integer.")

    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")

    if not isinstance(pretrained, bool):
        raise TypeError("pretrained must be a boolean.")

    weights = "DEFAULT" if pretrained else None

    model = resnet18(weights=weights)

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes)

    return model
