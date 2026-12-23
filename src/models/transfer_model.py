"""Transfer-learning backbone builder and freeze/unfreeze helpers."""

from __future__ import annotations

import torch.nn as nn


def freeze_backbone(model: nn.Module, head_names: tuple[str, ...] = ("fc", "classifier")) -> None:
    """Freeze all parameters except those belonging to classifier head modules."""
    for name, param in model.named_parameters():
        is_head = any(name.startswith(f"{h}.") or name == h for h in head_names)
        param.requires_grad = is_head


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all model parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def unfreeze_last_n_layers(model: nn.Module, n: int) -> None:
    """Unfreeze the last n parameter tensors for gradual fine-tuning."""
    params = list(model.parameters())
    if n <= 0:
        return
    for param in params[-n:]:
        param.requires_grad = True


def build_transfer_model(
    backbone_name: str = "mobilenet_v2",
    num_classes: int = 7,
    pretrained: bool = True,
    in_channels: int = 3,
    dropout: float = 0.3,
    freeze_features: bool = False,
) -> nn.Module:
    """Build a torchvision classification backbone adapted for num_classes.

    Supported backbones: mobilenet_v2 (default), resnet18, efficientnet_b0,
    mobilenet_v3_small.
    """
    from torchvision import models

    name = backbone_name.lower()
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        if in_channels != 3:
            first_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=False,
            )
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if in_channels != 3:
            old_conv = model.conv1
            model.conv1 = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if in_channels != 3:
            first_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=False,
            )
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        if in_channels != 3:
            first_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=False,
            )
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. "
            "Choose from: mobilenet_v2, resnet18, efficientnet_b0, mobilenet_v3_small."
        )

    if freeze_features:
        freeze_backbone(model)

    return model
