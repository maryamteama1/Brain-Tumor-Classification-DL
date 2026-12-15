# 2D Brain Tumor Classification Using Deep CNN Models

An end-to-end Deep Learning pipeline for automated 2D MRI brain tumor classification into four categories: **Glioma**, **Meningioma**, **Pituitary tumor**, and **No tumor**.

This project compares a custom CNN trained from scratch against pretrained transfer-learning backbones (ResNet18 and EfficientNet-B0) on 2D MRI slices, and ships an interactive Gradio demo with Grad-CAM explainability. The 2D formulation keeps memory and training time low enough to run comfortably on Google Colab (T4 GPU).

---

## 1. System & Model Architecture

The system processes 2D MRI images (`.jpg` / `.png`) through a four-stage pipeline: data cleaning and splitting, image preprocessing, CNN feature extraction and classification, and visual explainability.

```mermaid
flowchart TD
    subgraph S1 [1. Data Acquisition & Cleaning]
        A1[Raw 2D MRI Images<br/>glioma / meningioma / notumor / pituitary] --> D1[MD5 Deduplication<br/>Removes exact duplicate images]
        D1 --> M[Stratified Train / Validation split<br/>of the Training folder<br/>Test = official Testing folder]
        D1 --> E[EDA: class balance, image sizes, samples]
    end

    subgraph S2 [2. 2D Image Preprocessing - torchvision]
        M --> P1[Resize to 224 x 224<br/>Convert to 3-channel tensor]
        P1 --> P2[Normalization<br/>ImageNet mean / std]
        P2 --> P3[2D Data Augmentation - Train Only<br/>Random Flip, Rotation, ColorJitter]
        P3 --> P4[PyTorch DataLoaders]
    end

    subgraph S3 [3. CNN Backbones - PyTorch]
        P4 --> B1[Simple CNN<br/>Trained from scratch]
        P4 --> B2[ResNet18<br/>Pretrained, fine-tuned]
        P4 --> B3[EfficientNet-B0<br/>Pretrained, fine-tuned]
    end

    subgraph S4 [4. Classification & Explainability]
        B1 & B2 & B3 --> C1[2D Global Average Pooling]
        C1 --> C2[Dropout + Fully Connected Layer 4 Classes]
        C2 --> OUT[Softmax Predictions: glioma / meningioma / notumor / pituitary]
        C2 --> CAM[2D Grad-CAM Heatmap Overlay]
    end
```

### Architectural Breakdown

1. **Input Tensor Representation `(B, C, H, W)`:**
   * **B:** Batch size (`32` or `64` depending on GPU VRAM).
   * **C:** `3` channels (grayscale MRI is replicated to 3 channels so pretrained ImageNet weights can be used directly).
   * **H × W:** `224 × 224` spatial resolution per image.

2. **Feature Extractors:**
   * **Simple CNN (Baseline):** A custom stack of Conv2D, BatchNorm, ReLU and MaxPool blocks trained from scratch, used as the reference point for comparison.
   * **ResNet18:** Residual network pretrained on ImageNet. Skip connections ease optimization and make fine-tuning stable on small medical datasets.
   * **EfficientNet-B0:** Pretrained network using compound scaling and MBConv blocks, giving a strong accuracy-to-parameter ratio.

3. **Classification & Explainability Head:**
   * Features pass through **2D Global Average Pooling**, **Dropout**, and a **Linear (`num_classes=4`)** layer with Cross-Entropy loss.
   * **2D Grad-CAM** hooks into the final convolutional block to generate heatmaps confirming that predictions focus on actual tumor regions.

---

## 2. End-to-End Project Pipeline

### Stage 1: Data Curation & Splitting
* **Data loading:** images are read from class-named folders (`data/Training/<class>/*` and `data/Testing/<class>/*`).
* **MD5 deduplication:** the MD5 hash of every file is computed and exact duplicates are dropped, so the same image can never appear twice or in more than one split, including Train/Test overlap (prevents data leakage). After deduplication the dataset has **7,013** clean images.
* **Leakage-Free Splitting:** the Training folder is split with a **stratified** 80/20 Train/Validation split, and the official Testing folder is kept as the Test set. Final sizes: Train 4,343 / Validation 1,086 / Test 1,584.
* **EDA:** class distribution, image size statistics, number of duplicates removed, and sample grids per class.

### Stage 2: 2D Image Preprocessing (`torchvision`)
* **Spatial Standardization:** all images are resized to `224 × 224` and converted to 3-channel tensors.
* **Intensity Normalization:** images are normalized with the ImageNet mean and standard deviation.
* **On-the-Fly Augmentation:** `RandomHorizontalFlip`, `RandomRotation` and light `ColorJitter` are applied exclusively to the training split.
* **DataLoaders:** PyTorch `DataLoader`s with shuffling for training and deterministic ordering for validation.

### Stage 3: Model Training & Optimization (`PyTorch`)
* **Hardware Target:** Google Colab T4 GPU (16 GB VRAM).
* **Training Setup:**
  * **Loss Function:** Class-weighted `CrossEntropyLoss` to handle class imbalance.
  * **Optimizer & Scheduler:** `Adam` / `AdamW` with `ReduceLROnPlateau` or `CosineAnnealingLR`.
  * **Mixed Precision (AMP):** `torch.cuda.amp` (`FP16`) enabled to speed up training and cut memory usage.
  * **Checkpointing:** Automatically saves best model weights based on validation Macro F1-Score.

### Stage 4: Evaluation & Visual Verification
* **Quantitative Metrics:** Accuracy, Precision, Recall, Macro F1-Score, ROC-AUC curves, and Confusion Matrices across all 4 classes.
* **Qualitative Verification:** 2D Grad-CAM visualizations overlaying model attention onto the original MRI images.

---

## 3. Repository Structure

```text
brain-tumor-2d-classification/
├── src/
│   ├── dataset.py               # Loading, MD5 dedup, stratified split, DataLoaders
│   ├── eda.py                   # Exploratory data analysis and plots
│   ├── models.py                # Simple CNN, ResNet18, EfficientNet-B0 + build_model()
│   ├── train.py                 # Mixed-precision training & validation loop
│   ├── evaluate.py              # Metrics, ROC curves, and Confusion Matrix
│   └── gradcam.py               # 2D Grad-CAM heatmap extraction utility
├── checkpoints/                 # Saved best weights (not tracked by git)
├── data/                        # Dataset folders, one per class (not tracked by git)
├── project.ipynb                # Main notebook: EDA, training, evaluation
├── app.py                       # Gradio web demo for interactive inference
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 4. Team Roles & Workload Distribution

| Member | Role | Core Responsibilities & Deliverables |
| :--- | :--- | :--- |
| **Member 1** | **Data Engineering Lead** | Data loading, MD5 deduplication, stratified Train/Validation split, PyTorch `DataLoader`s, and EDA (`src/dataset.py`, `src/eda.py`, `project.ipynb`). |
| **Member 2** | **Models & Demo Lead** | Implement the CNN architectures (Simple CNN, ResNet18, EfficientNet-B0) with a unified `build_model()` function and build the Gradio demo app (`src/models.py`, `app.py`). |
| **Member 3** | **Training Lead** | Build `train.py` with FP16 Mixed Precision, class-weighted loss and best-checkpoint saving, and train all models on Colab T4. |
| **Member 4** | **Evaluation & Explainability Lead** | Run `evaluate.py` across all models (Confusion Matrix, F1, ROC-AUC) and generate `2D Grad-CAM` visuals. |

---

## 5. Quickstart & Usage

### 1. Installation
```bash
git clone https://github.com/<your-username>/brain-tumor-2d-classification.git
cd brain-tumor-2d-classification
pip install -r requirements.txt
```

### 2. Data Preparation & EDA
Place the dataset in `data/` with `Training/` and `Testing/` folders (each containing one folder per class), then open the notebook to run deduplication, splitting and EDA:
```bash
jupyter notebook project.ipynb
```

### 3. Model Training
```bash
# Train Simple CNN baseline
python src/train.py --model simple_cnn --epochs 30 --batch_size 32 --lr 1e-3

# Train ResNet18
python src/train.py --model resnet18 --epochs 30 --batch_size 32 --lr 1e-4

# Train EfficientNet-B0
python src/train.py --model efficientnet_b0 --epochs 30 --batch_size 32 --lr 1e-4
```

### 4. Evaluation & Grad-CAM Visualization
```bash
python src/evaluate.py --model resnet18 --weights checkpoints/resnet18_best.pth --gradcam
```

### 5. Run the Demo
```bash
python app.py
```
Open the local URL printed in the terminal, upload an MRI image, and get the predicted class with probabilities and a Grad-CAM overlay.