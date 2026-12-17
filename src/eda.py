import os
import random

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

    splits = prepare_splits(data_dir=data_dir, seed=seed, verbose=False)
    train_split, val_split, test_split, class_names = splits
    train_paths, train_labels = train_split
    val_paths, val_labels = val_split
    test_paths, test_labels = test_split

    # rasm tawzee3 el classes
    train_counts = []
    val_counts = []
    test_counts = []
    for i in range(len(class_names)):
        train_counts.append(train_labels.count(i))
        val_counts.append(val_labels.count(i))
        test_counts.append(test_labels.count(i))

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

    # 3ard 4 sowar mn kol class
    rng = random.Random(seed)
    fig, axes = plt.subplots(len(class_names), 4, figsize=(10, 10))
    for row in range(len(class_names)):
        cls = class_names[row]
        cls_paths = []
        for i in range(len(train_paths)):
            if train_labels[i] == row:
                cls_paths.append(train_paths[i])
        sample_paths = rng.sample(cls_paths, 4)
        for col in range(4):
            with Image.open(sample_paths[col]) as im:
                axes[row, col].imshow(im.convert("RGB"))
            axes[row, col].set_title(cls, fontsize=10)
            axes[row, col].axis("off")

    fig.suptitle("Sample MRI Images per Class", fontsize=13)
    fig.tight_layout()
    grid_path = os.path.join(output_dir, "sample_images.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7sab maqasat el sowar w 7fzha CSV
    all_paths = train_paths + val_paths + test_paths
    size_counts = {}
    widths = []
    heights = []

    for path in all_paths:
        with Image.open(path) as im:
            w, h = im.size
        if (w, h) in size_counts:
            size_counts[(w, h)] += 1
        else:
            size_counts[(w, h)] = 1
        widths.append(w)
        heights.append(h)

    smallest = None
    largest = None
    for size in size_counts:
        area = size[0] * size[1]
        if smallest is None or area < smallest[0] * smallest[1]:
            smallest = size
        if largest is None or area > largest[0] * largest[1]:
            largest = size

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

    size_list = []
    for size in size_counts:
        size_list.append((size_counts[size], size))
    size_list.sort(reverse=True)

    top_n = min(5, len(size_list))
    for i in range(top_n):
        count, size = size_list[i]
        w, h = size
        pct = (count / total) * 100
        rows.append({
            "metric": f"most_common_{i + 1}",
            "value": f"{w}x{h} ({count} images, {pct:.2f}%)",
        })

    csv_path = os.path.join(output_dir, "image_sizes_summary.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"Saved EDA files in {output_dir}:")
    print(f"  {dist_path}")
    print(f"  {grid_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    run_eda()
