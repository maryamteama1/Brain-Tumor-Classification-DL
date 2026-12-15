"""2D CNN models for brain tumor MRI classification.

Models (all take a (B, 3, 224, 224) ImageNet-normalized tensor, as produced by
src/dataset.py, and return (B, num_classes) logits):

    simple_cnn       custom CNN trained from scratch (baseline)
    resnet18         ImageNet-pretrained ResNet18, fine-tuned
    efficientnet_b0  ImageNet-pretrained EfficientNet-B0, fine-tuned

Typical usage:
    from src.models import build_model, save_checkpoint
    model = build_model("resnet18", num_classes=4)
    ...train...
    save_checkpoint("checkpoints/resnet18_best.pth", model, "resnet18",
                    class_names, img_size=224)
"""
import os

import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 4  # glioma, meningioma, notumor, pituitary
MODEL_NAMES = ("simple_cnn", "resnet18", "efficientnet_b0")


class ConvBlock(nn.Module):
    """Two 3x3 conv layers (BN + ReLU) followed by 2x2 max-pooling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """Baseline CNN trained from scratch: 4 conv blocks -> GAP -> Dropout -> Linear."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, num_classes=NUM_CLASSES, pretrained=True, dropout=0.3):
    """Create a model by name.

    Args:
        name: one of MODEL_NAMES.
        num_classes: number of output classes.
        pretrained: load ImageNet weights for resnet18 / efficientnet_b0
            (use False when you are about to load your own checkpoint).
        dropout: dropout probability before the final Linear layer.
    """
    name = name.lower()

    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.classifier[1].in_features, num_classes),
        )
        return model

    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")


def get_gradcam_target_layer(model, name):
    """Last convolutional block of each model (the layer Grad-CAM hooks into)."""
    name = name.lower()
    if name == "simple_cnn":
        return model.features[-1]
    if name == "resnet18":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unknown model '{name}'")


def count_parameters(model):
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(path, model, model_name, class_names, img_size=224, extra=None):
    """Save weights together with the metadata the demo app needs.

    `extra` may hold simple values only (floats, ints, strings, lists), e.g.
    {"epoch": 12, "val_macro_f1": 0.97}.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "img_size": img_size,
        "num_classes": len(class_names),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint and return (model_in_eval_mode, meta_dict).

    Works with checkpoints made by save_checkpoint(), and also with a plain
    state_dict as long as the file name starts with the model name
    (e.g. 'resnet18_best.pth').
    """
    ckpt = torch.load(path, map_location=device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        model_name = ckpt.get("model_name")
        class_names = ckpt.get("class_names")
        img_size = ckpt.get("img_size", 224)
    else:  # plain state_dict
        state_dict, class_names, img_size, model_name = ckpt, None, 224, None

    if model_name is None:
        base = os.path.basename(path).lower()
        matches = [n for n in MODEL_NAMES if base.startswith(n)]
        if not matches:
            raise ValueError(
                f"Cannot tell which model '{path}' belongs to. Save it with "
                "save_checkpoint() or start the file name with the model name."
            )
        model_name = matches[0]

    num_classes = len(class_names) if class_names else NUM_CLASSES
    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    meta = {"model_name": model_name, "class_names": class_names, "img_size": img_size}
    return model, meta


if __name__ == "__main__":
    # Quick smoke test: every model must map (2, 3, 224, 224) -> (2, NUM_CLASSES).
    x = torch.randn(2, 3, 224, 224)
    for n in MODEL_NAMES:
        m = build_model(n, pretrained=False).eval()
        with torch.no_grad():
            out = m(x)
        total, trainable = count_parameters(m)
        print(f"{n:16s} output={tuple(out.shape)}  params={total / 1e6:.2f}M")
