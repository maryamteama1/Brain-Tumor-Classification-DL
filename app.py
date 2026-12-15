"""Gradio demo: upload a brain MRI image -> predicted tumor class + Grad-CAM.

Run from the repository root:
    python app.py                 # local
    python app.py --share         # public link (useful on Colab)

Checkpoints are read from ./checkpoints (override with --ckpt-dir). Each file
should be created with src.models.save_checkpoint(), or be a plain state_dict
whose file name starts with the model name (e.g. resnet18_best.pth).
"""
import argparse
import glob
import os

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

try:
    from src.dataset import CLASS_NAMES, get_transforms
    from src.models import get_gradcam_target_layer, load_checkpoint
except ImportError:
    from dataset import CLASS_NAMES, get_transforms
    from models import get_gradcam_target_layer, load_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary tumor",
}

DISCLAIMER = (
    "⚠️ Educational demo only. This is a university project and **not** a "
    "medical device; it must not be used for diagnosis."
)

_model_cache = {}
_transform_cache = {}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def list_checkpoints(ckpt_dir):
    files = glob.glob(os.path.join(ckpt_dir, "*.pth")) + glob.glob(os.path.join(ckpt_dir, "*.pt"))
    return sorted(os.path.basename(f) for f in files)


def get_model(ckpt_dir, ckpt_name):
    key = os.path.join(ckpt_dir, ckpt_name)
    if key not in _model_cache:
        _model_cache[key] = load_checkpoint(key, device=DEVICE)
    return _model_cache[key]


def get_eval_transform(img_size):
    # Same preprocessing as the validation/test DataLoaders in src/dataset.py.
    if img_size not in _transform_cache:
        _, eval_transform = get_transforms(img_size=img_size, use_aug=False)
        _transform_cache[img_size] = eval_transform
    return _transform_cache[img_size]


def compute_gradcam(model, layer, x, class_idx):
    """Grad-CAM heatmap in [0, 1] with the same H x W as the input tensor."""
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


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def make_predict_fn(ckpt_dir):
    def predict(image, ckpt_name, show_cam):
        if image is None:
            raise gr.Error("Please upload an MRI image first.")
        if not ckpt_name:
            raise gr.Error(f"No model checkpoint found in '{ckpt_dir}/'. Train a model first.")

        model, meta = get_model(ckpt_dir, ckpt_name)
        class_names = meta["class_names"] or CLASS_NAMES
        img_size = meta["img_size"]

        img = image.convert("RGB")
        x = get_eval_transform(img_size)(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

        top = int(probs.argmax())
        label_probs = {DISPLAY_NAMES.get(c, c): float(p) for c, p in zip(class_names, probs)}

        cam_img = None
        if show_cam:
            layer = get_gradcam_target_layer(model, meta["model_name"])
            cam = compute_gradcam(model, layer, x, top)
            cam_img = overlay_cam(img, cam)

        summary = (
            f"**Prediction:** {DISPLAY_NAMES.get(class_names[top], class_names[top])} "
            f"({probs[top] * 100:.1f}% confidence)  \n"
            f"**Model:** {meta['model_name']}  \n\n{DISCLAIMER}"
        )
        return label_probs, cam_img, summary

    return predict


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def build_demo(ckpt_dir="checkpoints"):
    checkpoints = list_checkpoints(ckpt_dir)
    default = next((c for c in checkpoints if "resnet18" in c.lower()), checkpoints[0] if checkpoints else None)

    with gr.Blocks(title="Brain Tumor MRI Classification") as demo:
        gr.Markdown(
            "# 🧠 Brain Tumor MRI Classification\n"
            "Upload a 2D brain MRI image to classify it as **glioma**, **meningioma**, "
            "**pituitary tumor** or **no tumor**. The Grad-CAM map shows which regions "
            "influenced the prediction.\n\n" + DISCLAIMER
        )
        if not checkpoints:
            gr.Markdown(f"**No checkpoints found in `{ckpt_dir}/`.** Train a model and save it there first.")

        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="MRI image")
                model_dd = gr.Dropdown(choices=checkpoints, value=default, label="Model checkpoint")
                cam_cb = gr.Checkbox(value=True, label="Show Grad-CAM")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=4, label="Class probabilities")
                cam_out = gr.Image(label="Grad-CAM overlay")
                summary = gr.Markdown()

        btn.click(make_predict_fn(ckpt_dir), [image, model_dd, cam_cb], [label, cam_out, summary])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()

    build_demo(args.ckpt_dir).launch(share=args.share)
