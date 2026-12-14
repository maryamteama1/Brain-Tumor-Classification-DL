import os
import random
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

try:
    from src.dataset import prepare_splits
except ImportError:
    from dataset import prepare_splits


def run_eda(data_dir="data", output_dir="outputs/eda", seed=42):
    os.makedirs(output_dir, exist_ok=True)

    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels), class_names = (
        prepare_splits(data_dir=data_dir, seed=seed, verbose=False)
    )

    train_counts = [train_labels.count(i) for i in range(len(class_names))]
    val_counts = [val_labels.count(i) for i in range(len(class_names))]
    test_counts = [test_labels.count(i) for i in range(len(class_names))]

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_train = ax.bar(x - width, train_counts, width, label="Train")
    bars_val = ax.bar(x, val_counts, width, label="Validation")
    bars_test = ax.bar(x + width, test_counts, width, label="Test")

    for bars in (bars_train, bars_val, bars_test):
        ax.bar_label(bars, padding=2, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution After Deduplication")
    ax.legend()
    ax.set_ylim(0, max(train_counts) * 1.15)
    fig.tight_layout()
    dist_path = os.path.join(output_dir, "class_distribution.png")
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    rng = random.Random(seed)
    fig, axes = plt.subplots(len(class_names), 4, figsize=(10, 10))
    for row, cls in enumerate(class_names):
        cls_paths = [p for p, y in zip(train_paths, train_labels) if y == row]
        for col, img_path in enumerate(rng.sample(cls_paths, 4)):
            with Image.open(img_path) as im:
                axes[row, col].imshow(im.convert("RGB"))
            axes[row, col].set_title(cls, fontsize=10)
            axes[row, col].axis("off")

    fig.suptitle("Sample MRI Images per Class", fontsize=13)
    fig.tight_layout()
    grid_path = os.path.join(output_dir, "sample_images.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    all_paths = train_paths + val_paths + test_paths
    size_counts = Counter()
    widths, heights = [], []

    for p in all_paths:
        with Image.open(p) as im:
            w, h = im.size
        size_counts[(w, h)] += 1
        widths.append(w)
        heights.append(h)

    smallest = min(size_counts.keys(), key=lambda s: s[0] * s[1])
    largest = max(size_counts.keys(), key=lambda s: s[0] * s[1])
    total = len(all_paths)

    rows = [
        {"metric": "total_clean_images", "value": str(total)},
        {"metric": "unique_sizes", "value": str(len(size_counts))},
        {"metric": "min_width", "value": str(min(widths))},
        {"metric": "max_width", "value": str(max(widths))},
        {"metric": "min_height", "value": str(min(heights))},
        {"metric": "max_height", "value": str(max(heights))},
        {"metric": "smallest_dimensions", "value": f"{smallest[0]}x{smallest[1]}"},
        {"metric": "largest_dimensions", "value": f"{largest[0]}x{largest[1]}"},
    ]

    for rank, ((w, h), count) in enumerate(size_counts.most_common(5), start=1):
        pct = (count / total) * 100
        rows.append({"metric": f"most_common_{rank}", "value": f"{w}x{h} ({count} images, {pct:.2f}%)"})

    csv_path = os.path.join(output_dir, "image_sizes_summary.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"Saved EDA files in {output_dir}:")
    print(f"  {dist_path}")
    print(f"  {grid_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    run_eda()
