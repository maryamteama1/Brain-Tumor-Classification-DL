import os
import hashlib
import random

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def get_md5(filepath):
    # 7sab el MD5 hash ll sora
    with open(filepath, "rb") as f:
        data = f.read()
    return hashlib.md5(data).hexdigest()


def load_clean_splits(data_dir="data", verbose=True):
    train_dir = os.path.join(data_dir, "Training")
    test_dir = os.path.join(data_dir, "Testing")

    train_paths = []
    train_labels = []
    seen_train = set()
    raw_train = {}
    clean_train = {}
    raw_train_total = 0
    train_dups = 0

    for label, cls in enumerate(CLASS_NAMES):
        raw_train[cls] = 0
        clean_train[cls] = 0
        cls_dir = os.path.join(train_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(IMG_EXTS):
                continue
            fpath = os.path.join(cls_dir, fname)
            raw_train[cls] += 1
            raw_train_total += 1
            file_hash = get_md5(fpath)
            # skip ll mtkrar fel memory
            if file_hash in seen_train:
                train_dups += 1
                continue
            seen_train.add(file_hash)
            train_paths.append(fpath)
            train_labels.append(label)
            clean_train[cls] += 1

    test_paths = []
    test_labels = []
    seen_test = set()
    raw_test = {}
    clean_test = {}
    raw_test_total = 0
    test_dups = 0
    cross_dups = 0

    for label, cls in enumerate(CLASS_NAMES):
        raw_test[cls] = 0
        clean_test[cls] = 0
        cls_dir = os.path.join(test_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(IMG_EXTS):
                continue
            fpath = os.path.join(cls_dir, fname)
            raw_test[cls] += 1
            raw_test_total += 1
            file_hash = get_md5(fpath)
            # mn3 el data leakage ben train w test
            if file_hash in seen_train:
                cross_dups += 1
                continue
            if file_hash in seen_test:
                test_dups += 1
                continue
            seen_test.add(file_hash)
            test_paths.append(fpath)
            test_labels.append(label)
            clean_test[cls] += 1

    if verbose:
        raw_total = raw_train_total + raw_test_total
        clean_total = len(train_paths) + len(test_paths)
        print(f"Raw images: {raw_total} (Training: {raw_train_total}, Testing: {raw_test_total})")
        print(f"Duplicates skipped - Training: {train_dups}, Testing: {test_dups}, Train/Test overlap: {cross_dups}")
        print(f"Clean images: {clean_total} (Training: {len(train_paths)}, Testing: {len(test_paths)})")
        for cls in CLASS_NAMES:
            print(f"  {cls:12s} | Train: {raw_train[cls]} -> {clean_train[cls]} | Test: {raw_test[cls]} -> {clean_test[cls]}")

    return train_paths, train_labels, test_paths, test_labels, list(CLASS_NAMES)


def prepare_splits(data_dir="data", seed=42, verbose=True):
    train_all_paths, train_all_labels, test_paths, test_labels, class_names = load_clean_splits(
        data_dir=data_dir, verbose=verbose
    )

    # ta2seem 80/20 stratified
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_all_paths,
        train_all_labels,
        test_size=0.2,
        stratify=train_all_labels,
        random_state=seed,
    )

    return (
        (train_paths, train_labels),
        (val_paths, val_labels),
        (test_paths, test_labels),
        class_names,
    )


def get_transforms(img_size=224, use_aug=True):
    # resize 224x224 w ImageNet normalize
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    if not use_aug:
        return eval_transform, eval_transform

    # augmentation 3la el train bs
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, eval_transform


class MRIDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        # 3adad el sowar
        return len(self.image_paths)

    def __getitem__(self, idx):
        with Image.open(self.image_paths[idx]) as im:
            # ta7wel el sora l 3 channels RGB
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


def get_dataloaders(data_dir="data", batch_size=32, img_size=224, use_aug=True, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    splits = prepare_splits(data_dir=data_dir, seed=seed, verbose=True)
    train_split, val_split, test_split, class_names = splits
    train_paths, train_labels = train_split
    val_paths, val_labels = val_split
    test_paths, test_labels = test_split

    train_transform, eval_transform = get_transforms(img_size=img_size, use_aug=use_aug)

    train_ds = MRIDataset(train_paths, train_labels, transform=train_transform)
    val_ds = MRIDataset(val_paths, val_labels, transform=eval_transform)
    test_ds = MRIDataset(test_paths, test_labels, transform=eval_transform)

    use_cuda = torch.cuda.is_available()
    # 0 3la Windows w 2 3la Colab GPU
    if use_cuda and os.name != "nt":
        num_workers = 2
    else:
        num_workers = 0

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    return train_loader, val_loader, test_loader, class_names


if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_names = get_dataloaders(data_dir="data")
    print(f"Splits -> Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))
    print(f"Batch images: {images.shape} ({images.dtype})")
    print(f"Batch labels: {labels.shape} ({labels.dtype})")
    print(f"Classes: {class_names}")
