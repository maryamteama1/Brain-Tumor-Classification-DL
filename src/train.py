"""Training pipeline (Member 3).

Trains any model from `build_model()` with:
  - class-weighted CrossEntropyLoss (weights come from the TRAIN labels only)
  - FP16 mixed precision (automatically off when CUDA is not available)
  - AdamW + learning-rate scheduler
  - early stopping and best-checkpoint saving based on validation Macro F1
  - training history (loss, accuracy, precision, recall, Macro F1 per epoch)

The test set is never used here. Test evaluation belongs to src/evaluate.py.

Command line (run from the project root):
    python src/train.py --model simple_cnn --epochs 30 --batch_size 32 --lr 1e-3
    python src/train.py --model resnet18 --epochs 30
    python src/train.py --model efficientnet_b0 --epochs 30
"""

import argparse
import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

try:  # works from the project root (notebooks) ...
    from src.dataset import MRIDataset, get_dataloaders, get_transforms
    from src.models import MODEL_NAMES, build_model, save_checkpoint
except ImportError:  # ... and when running `python src/train.py`
    from dataset import MRIDataset, get_dataloaders, get_transforms
    from models import MODEL_NAMES, build_model, save_checkpoint

# Starting learning rates (from the README): the small CNN is trained from
# scratch, the pretrained networks are only fine-tuned.
DEFAULT_LR = {"simple_cnn": 1e-3, "resnet18": 1e-4, "efficientnet_b0": 1e-4}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def set_seed(seed=42, deterministic=True):
    """Fix all random number generators so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_class_weights(train_labels, num_classes):
    """weight = N / (num_classes * count): rare classes get a larger weight.

    Only the TRAIN labels are used, so nothing leaks from validation or test.
    """
    counts = np.bincount(np.asarray(train_labels), minlength=num_classes)
    counts = np.maximum(counts, 1)  # avoid division by zero
    weights = len(train_labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics(y_true, y_pred, num_classes):
    """Accuracy plus macro-averaged precision, recall and F1."""
    kwargs = dict(labels=list(range(num_classes)), average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kwargs)),
        "recall": float(recall_score(y_true, y_pred, **kwargs)),
        "f1": float(f1_score(y_true, y_pred, **kwargs)),
    }


def make_loaders(train_loader, val_loader, batch_size=None, use_aug=True, img_size=224, seed=42):
    """Rebuild the Train/Val loaders, changing only the batch size and/or the
    augmentation switch.

    It re-uses the SAME image paths and labels of the existing loaders (so the
    split never changes and nothing is hashed or downloaded again) and the
    existing `get_transforms()` from src/dataset.py. Validation always uses the
    plain evaluation transform. The test loader is not involved at all.
    """
    batch_size = batch_size or train_loader.batch_size
    train_tf, eval_tf = get_transforms(img_size=img_size, use_aug=use_aug)
    train_ds = MRIDataset(train_loader.dataset.image_paths, train_loader.dataset.labels, train_tf)
    val_ds = MRIDataset(val_loader.dataset.image_paths, val_loader.dataset.labels, eval_tf)

    generator = torch.Generator()
    generator.manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
    )
    new_train = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    new_val = DataLoader(val_ds, shuffle=False, **common)
    return new_train, new_val


def checkpoint_path(model_name, tag="", save_dir="checkpoints"):
    """checkpoints/<model>_best.pth  or  checkpoints/<model>_<tag>_best.pth"""
    middle = f"_{tag}" if tag else ""
    return os.path.join(save_dir, f"{model_name}{middle}_best.pth")


def load_run_info(path):
    """Read the training summary (history, best epoch, config...) stored inside a checkpoint."""
    return torch.load(path, map_location="cpu")["extra"]


def make_scaler(use_amp):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # older PyTorch versions
        return torch.cuda.amp.GradScaler(enabled=use_amp)


def make_scheduler(name, optimizer, epochs):
    if name == "plateau":  # halve the LR when validation Macro F1 stops improving
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name in (None, "none"):
        return None
    raise ValueError("scheduler must be 'plateau', 'cosine' or 'none'")


# --------------------------------------------------------------------------
# One epoch of training / validation
# --------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss, y_true, y_pred = 0.0, [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()  # the scaler does nothing when AMP is off
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
    return total_loss / len(y_true), y_true, y_pred


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
    return total_loss / len(y_true), y_true, y_pred


# --------------------------------------------------------------------------
# Full training run
# --------------------------------------------------------------------------
def train_model(
    model_name,
    train_loader,
    val_loader,
    class_names,
    epochs=30,
    lr=None,
    weight_decay=1e-4,
    dropout=0.3,
    patience=7,
    scheduler="plateau",
    amp=True,
    pretrained=True,
    seed=42,
    save_path=None,
    img_size=224,
    device=None,
    verbose=True,
):
    """Train one model and return a dict with the best model and its history.

    Early stopping and checkpointing both use validation Macro F1.
    save_path=None -> no checkpoint is written (used for quick trial runs).
    patience=None  -> early stopping is switched off.
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {MODEL_NAMES}")
    device = device or get_device()
    use_amp = bool(amp) and device.type == "cuda"  # safe fallback: plain FP32 on CPU
    lr = lr if lr is not None else DEFAULT_LR[model_name]
    num_classes = len(class_names)

    set_seed(seed)  # same seed -> same initial weights, so comparisons are fair
    model = build_model(model_name, num_classes=num_classes, pretrained=pretrained, dropout=dropout).to(device)

    weights = compute_class_weights(train_loader.dataset.labels, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = make_scheduler(scheduler, optimizer, epochs)
    scaler = make_scaler(use_amp)

    config = {
        "model_name": model_name, "epochs": int(epochs), "lr": float(lr),
        "weight_decay": float(weight_decay), "dropout": float(dropout),
        "batch_size": int(train_loader.batch_size), "patience": patience,
        "scheduler": str(scheduler), "amp": bool(use_amp), "pretrained": bool(pretrained),
        "seed": int(seed),
        # with use_aug=False the train and val transforms are the same object
        "augmentation": bool(train_loader.dataset.transform is not val_loader.dataset.transform),
    }
    if verbose:
        print(f"Training {model_name} on {device} | AMP FP16: {use_amp} | "
                f"class weights: {[round(w, 2) for w in weights.cpu().tolist()]}")

    keys = ["train_loss", "train_acc", "train_f1", "val_loss", "val_acc",
            "val_precision", "val_recall", "val_f1", "lr"]
    history = {k: [] for k in keys}
    best_f1, best_epoch, best_state, best_val = -1.0, 0, None, None
    epochs_without_gain, stopped_early = 0, False
    start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, t_true, t_pred = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp)
        val_loss, v_true, v_pred = validate(model, val_loader, criterion, device, use_amp)
        train_m = compute_metrics(t_true, t_pred, num_classes)
        val_m = compute_metrics(v_true, v_pred, num_classes)
        current_lr = optimizer.param_groups[0]["lr"]

        values = [train_loss, train_m["accuracy"], train_m["f1"], val_loss, val_m["accuracy"],
                    val_m["precision"], val_m["recall"], val_m["f1"], current_lr]
        for key, value in zip(keys, values):
            history[key].append(float(value))

        if scheduler == "plateau":
            lr_scheduler.step(val_m["f1"])
        elif lr_scheduler is not None:
            lr_scheduler.step()

        improved = val_m["f1"] > best_f1
        if improved:
            best_f1, best_epoch, best_val = val_m["f1"], epoch, val_m
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            epochs_without_gain = 0
            if save_path:  # save at once, so a Colab disconnect does not lose the best model
                partial = {"name": os.path.basename(save_path), "config": config, "best_epoch": best_epoch,
                            "best_val": best_val, "history": history, "epochs_run": epoch}
                save_checkpoint(save_path, model, model_name, class_names, img_size, extra=partial)
        else:
            epochs_without_gain += 1

        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | train loss {train_loss:.4f} acc {train_m['accuracy']:.4f} | "
                    f"val loss {val_loss:.4f} acc {val_m['accuracy']:.4f} F1 {val_m['f1']:.4f} | "
                    f"lr {current_lr:.1e} | {time.time() - t0:.0f}s" + ("  <- best" if improved else ""))

        if patience is not None and epochs_without_gain >= patience:
            stopped_early = True
            if verbose:
                print(f"Early stopping: no validation F1 gain for {patience} epochs.")
            break

    model.load_state_dict(best_state)  # hand back the BEST model, not the last one
    info = {
        "name": os.path.basename(save_path) if save_path else model_name,
        "config": config, "best_epoch": best_epoch, "best_val": best_val, "history": history,
        "epochs_run": len(history["val_f1"]), "stopped_early": stopped_early,
        "train_seconds": float(time.time() - start), "checkpoint_path": save_path,
    }
    if save_path:  # final save: the same best weights, now with the complete history
        save_checkpoint(save_path, model, model_name, class_names, img_size, extra=info)
    if verbose:
        print(f"Done. Best val Macro F1 {best_f1:.4f} at epoch {best_epoch} "
              f"({info['train_seconds'] / 60:.1f} min)" + (f" -> {save_path}" if save_path else ""))
    return {"model": model, **info}


# --------------------------------------------------------------------------
# Result helpers used by the notebooks
# --------------------------------------------------------------------------
def result_row(label, info):
    """One table row (validation metrics at the best epoch) for a finished run."""
    best = info["best_val"]
    return {
        "Run": label,
        "Best epoch": info["best_epoch"],
        "Epochs run": info["epochs_run"],
        "Val Accuracy": round(best["accuracy"], 4),
        "Val Precision": round(best["precision"], 4),
        "Val Recall": round(best["recall"], 4),
        "Val Macro F1": round(best["f1"], 4),
        "Time (min)": round(info["train_seconds"] / 60, 1),
    }


def plot_curves(runs):
    """runs = {label: info}. One row per run: loss curves (left), accuracy curves (right)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(runs), 2, figsize=(11, 3.4 * len(runs)), squeeze=False)
    for row, (label, info) in enumerate(runs.items()):
        h = info["history"]
        epochs = range(1, len(h["val_f1"]) + 1)
        for ax, key, name in [(axes[row][0], "loss", "Loss"), (axes[row][1], "acc", "Accuracy")]:
            ax.plot(epochs, h[f"train_{key}"], label="train")
            ax.plot(epochs, h[f"val_{key}"], label="validation")
            ax.axvline(info["best_epoch"], color="gray", linestyle=":", label="best epoch")
            ax.set_title(f"{label} - {name}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)
            ax.legend()
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------
# Command line entry point
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a brain tumor classifier.")
    parser.add_argument("--model", default="simple_cnn", choices=MODEL_NAMES)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None, help="default depends on the model")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--scheduler", default="plateau", choices=["plateau", "cosine", "none"])
    parser.add_argument("--no_aug", action="store_true", help="train without data augmentation")
    parser.add_argument("--no_amp", action="store_true", help="disable FP16 mixed precision")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    train_loader, val_loader, _test_loader, class_names = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size, use_aug=not args.no_aug, seed=args.seed
    )  # the test loader is ignored on purpose
    train_model(
        args.model, train_loader, val_loader, class_names,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, dropout=args.dropout,
        patience=args.patience, scheduler=args.scheduler, amp=not args.no_amp, seed=args.seed,
        save_path=checkpoint_path(args.model, "noaug" if args.no_aug else "", args.save_dir),
    )


if __name__ == "__main__":
    main()
