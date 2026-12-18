"""Grad-CAM helpers adapted from the repository's Gradio demo."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image

from src.dataset import IMAGENET_MEAN, IMAGENET_STD

def compute_gradcam(model, layer, x, class_idx):
    store = {}

    def forward_hook(_module, _inp, out):
        store["act"] = out.detach()
        out.register_hook(lambda grad: store.__setitem__("grad", grad.detach()))

    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)
            logits[0, class_idx].backward()
    finally:
        handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy()


def overlay_cam(pil_img, cam, alpha=0.4):
    h, w = cam.shape
    base = np.asarray(pil_img.resize((w, h))).astype(np.float32) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * base + alpha * heat
    return (out * 255).clip(0, 255).astype(np.uint8)
def show_gradcam_examples(model, layer, test_loader, device, class_names):
    """Display up to one correct and one incorrect test prediction."""
    model.eval()
    examples = {}
    for images, labels in test_loader:
        with torch.no_grad():
            predictions = model(images.to(device)).argmax(dim=1).cpu()

        for image, label, prediction in zip(images, labels.tolist(), predictions.tolist()):
            outcome = "Correct" if label == prediction else "Incorrect"
            if outcome not in examples:
                examples[outcome] = (image, label, prediction)
        if len(examples) == 2:
            break

    if not examples:
        return

    fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 4), squeeze=False)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    for ax, (outcome, (image, label, prediction)) in zip(axes[0], examples.items()):
        original = to_pil_image((image * std + mean).clamp(0, 1))
        cam = compute_gradcam(model, layer, image.unsqueeze(0).to(device), prediction)
        ax.imshow(overlay_cam(original, cam))
        ax.set_title(
            f"{outcome}: true {class_names[label]}\npredicted {class_names[prediction]}"
        )
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    plt.close(fig)
