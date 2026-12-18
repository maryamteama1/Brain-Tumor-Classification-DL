"""Measure test performance on clean and slightly degraded MRI images."""

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torchvision.transforms.functional import gaussian_blur

from src.dataset import IMAGENET_MEAN, IMAGENET_STD


def dim_images(images):
    """Reduce brightness in pixel space, then restore ImageNet normalization."""
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    pixels = (images * std + mean).clamp(0, 1)
    return (pixels * 0.75 - mean) / std


@torch.inference_mode()
def evaluate_model(model, test_loader, device, class_names):
    """Compare the same test images under three conditions."""
    model.eval()
    true_labels = []
    predictions = {"Clean": [], "Gaussian blur": [], "Lower brightness": []}

    for images, labels in test_loader:
        images = images.to(device)
        true_labels.extend(labels.tolist())
        cases = {
            "Clean": images,
            "Gaussian blur": gaussian_blur(images, kernel_size=5, sigma=1.0),
            "Lower brightness": dim_images(images),
        }
        for name, batch in cases.items():
            predicted = model(batch).argmax(dim=1)
            predictions[name].extend(predicted.cpu().tolist())

    if not true_labels:
        raise ValueError("The test set is empty.")

    labels = list(range(len(class_names)))
    scores = {}
    for name, predicted in predictions.items():
        scores[name] = {
            "Accuracy": accuracy_score(true_labels, predicted),
            "Macro F1": f1_score(
                true_labels, predicted, labels=labels,
                average="macro", zero_division=0,
            ),
        }

    matrix = confusion_matrix(true_labels, predictions["Clean"], labels=labels)
    return scores, matrix
