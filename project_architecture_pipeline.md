# Brain Tumor MRI Classification (2D)

An end-to-end Deep Learning pipeline for classifying 2D brain MRI images into tumor categories, with a clean data pipeline (deduplication + stratified split), multiple CNN models for comparison, and an interactive Gradio demo.

> **Note:** the class names below follow the Brain Tumor MRI dataset (glioma / meningioma / pituitary / no tumor). Update them if your dataset differs.

---

## 1. Pipeline Overview

```mermaid
flowchart TD
    subgraph S1 [1. Data - Member 1]
        A[Raw MRI Images 2D] --> B[MD5 Deduplication<br/>removes exact duplicate images]
        B --> C[Stratified Train / Val Split]
        C --> D[PyTorch Datasets + DataLoaders<br/>Resize, Normalize, Augmentation - train only]
        B --> E[EDA: class balance, image sizes, samples]
    end

    subgraph S2 [2. Models - Member 2]
        D --> M1[Baseline CNN<br/>from scratch]
        D --> M2[ResNet18<br/>transfer learning]
        D --> M3[EfficientNet-B0<br/>transfer learning]
    end

    subgraph S3 [3. Evaluation]
        M1 & M2 & M3 --> R[Accuracy / Precision / Recall / Macro F1<br/>Confusion Matrix]
        R --> BEST[Best checkpoint]
    end

    subgraph S4 [4. Demo - Member 2]
        BEST --> APP[Gradio App<br/>Upload MRI -> Top-k probabilities]
    end
```

---

## 2. Stages in Detail

### Stage 1: Data Engineering (Member 1)
* **Data loading:** reads images from class-named folders (`data/<class_name>/*.jpg`).
* **MD5 deduplication:** computes the MD5 hash of each file and drops exact duplicates, so the same image can never appear in both Train and Val (prevents data leakage).
* **Stratified Train/Val split:** keeps the same class proportions in both splits.
* **DataLoaders:** images are resized, converted to tensors and normalized. Augmentation (random flip / small rotation) is applied to the training split only.
* **EDA:** class distribution, image size statistics, duplicates found, and sample grids per class.

### Stage 2: Models (Member 2)
All models output logits for `num_classes` and are created through one function: `build_model(name, num_classes)`.

| Model | Type | Purpose |
| :--- | :--- | :--- |
| `simple_cnn` | Custom CNN from scratch | Baseline |
| `resnet18` | Pretrained (ImageNet), fine-tuned | Strong, lightweight transfer learning |
| `efficientnet_b0` | Pretrained (ImageNet), fine-tuned | Accuracy/efficiency trade-off |

### Stage 3: Training & Evaluation
* **Loss:** `CrossEntropyLoss` (class-weighted if EDA shows imbalance).
* **Optimizer:** `Adam` / `AdamW` with a learning-rate scheduler.
* **Checkpointing:** best weights saved by validation Macro F1.
* **Metrics:** Accuracy, Precision, Recall, Macro F1, Confusion Matrix.

### Stage 4: Gradio Demo (Member 2)
* Upload an MRI image and get the predicted class with probabilities for each class.
* Uses exactly the same preprocessing as the validation DataLoader.
* Loads the best checkpoint from `checkpoints/`.

---

## 3. Repository Structure

```text
brain-tumor-mri-classification/
├── src/
│   ├── dataset.py        # Loading, MD5 dedup, stratified split, DataLoaders
│   ├── eda.py            # Exploratory data analysis and plots
│   └── models.py         # Model definitions + build_model()
├── app.py                # Gradio demo
├── project.ipynb         # Main notebook: EDA, training, evaluation
├── checkpoints/          # Saved model weights (not tracked by git)
├── data/                 # Dataset (not tracked by git)
├── requirements.txt
└── README.md
```

---

## 4. Team Roles

| Member | Responsibilities | Files |
| :--- | :--- | :--- |
| **Member 1** | Data loading, MD5 deduplication, stratified Train/Val split, PyTorch DataLoaders, EDA | `src/dataset.py`, `src/eda.py`, `project.ipynb` |
| **Member 2** | Model architectures and Gradio demo app | `src/models.py`, `app.py` |

---

## 5. Quickstart

### Installation
```bash
git clone https://github.com/<your-username>/brain-tumor-mri-classification.git
cd brain-tumor-mri-classification
pip install -r requirements.txt
```

### Data
Place the dataset in `data/` with one folder per class, then run the notebook:
```bash
jupyter notebook project.ipynb
```

### Run the Demo
```bash
python app.py
```
Then open the local URL printed in the terminal and upload an MRI image.

---

## 6. Requirements
`torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `Pillow`, `gradio`
