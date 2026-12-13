# 3D Brain Tumor Classification Using Deep Spatiotemporal Models

An end-to-end Deep Learning pipeline for automated 3D MRI brain tumor classification into three clinical categories: **High-Grade Glioma (HGG)**, **Low-Grade Glioma (LGG)**, and **Healthy** brains.

Inspired by *"Classification of brain tumours in MR images using deep spatiotemporal models"* (*Scientific Reports*, 2022), this project treats sequential 3D MRI slices as spatiotemporal frames—achieving near-3D CNN accuracy with significantly lower memory overhead and faster training on Google Colab (T4 GPU).

---

## 1. System & Model Architecture

The system processes raw 3D NIfTI volumes (`.nii` / `.nii.gz`) through a four-stage pipeline: volumetric preprocessing, spatiotemporal feature extraction, classification, and 3D visual explainability.

```mermaid
flowchart TD
    subgraph S1 [1. Data Acquisition & Metadata]
        A1[BraTS 2019 Dataset<br/>T1ce Modality: HGG & LGG] --> M[metadata.csv<br/>Patient-Level Stratified Split<br/>70% Train / 15% Val / 15% Test]
        A2[IXI Dataset<br/>T1 Modality: Healthy Brains] --> M
    end

    subgraph S2 [2. 3D Volumetric Preprocessing - TorchIO]
        M --> P1[Z-Score Intensity Normalization<br/>Eliminates multi-scanner bias]
        P1 --> P2[Foreground Crop / Pad & Resize<br/>Standardized Tensor: 1 x 32 x 112 x 112]
        P2 --> P3[3D Data Augmentation - Train Only<br/>Random Flip & Random Affine]
        P3 --> P4[Cached .pt Tensors on Google Drive]
    end

    subgraph S3 [3. Spatiotemporal Backbones - PyTorch]
        P4 --> B1[ResNet 2+1D<br/>2D Spatial 1x3x3 + 1D Depth 3x1x1]
        P4 --> B2[ResNet Mixed Convolution MC3<br/>Early 3D Conv + Deep 2D Conv]
        P4 --> B3[ResNet 3D Baseline<br/>Full 3x3x3 Convolutions]
    end

    subgraph S4 [4. Classification & Explainability]
        B1 & B2 & B3 --> C1[3D Global Average Pooling]
        C1 --> C2[Dropout + Fully Connected Layer 3 Classes]
        C2 --> OUT[Softmax Predictions: Healthy / LGG / HGG]
        C2 --> CAM[3D Grad-CAM Heatmap Overlay]
    end
```

### Architectural Breakdown

1. **Input Tensor Representation `(B, C, D, H, W)`:**
   * **B:** Batch size (`4` or `8` depending on GPU VRAM).
   * **C:** `1` grayscale channel (the first convolutional stem is adapted from 3 RGB channels to `in_channels=1`).
   * **D (Depth):** `32` consecutive axial brain slices treated as the temporal/depth axis.
   * **H × W:** `112 × 112` spatial resolution per slice.

2. **Spatiotemporal Feature Extractors:**
   * **ResNet (2+1)D:** Factorizes heavy 3D convolutions into a **2D spatial convolution** (`1×3×3`) to capture intra-slice tumor boundaries, followed by a **1D depth convolution** (`3×1×1`) to model inter-slice volumetric continuity.
   * **ResNet Mixed Convolution (MC3):** Uses 3D convolutions in early layers to capture fine volumetric structures, switching to 2D convolutions in deeper layers to reduce parameter count and prevent overfitting.
   * **ResNet 3D (Baseline):** Standard 3D residual network used to benchmark accuracy, training time, and VRAM consumption against spatiotemporal models.

3. **Classification & Explainability Head:**
   * Features pass through **3D Global Average Pooling**, **Dropout**, and a **Linear (`num_classes=3`)** layer with Cross-Entropy loss.
   * **3D Grad-CAM** hooks into the final convolutional block to generate volumetric heatmaps confirming that predictions focus on actual tumor regions.

---

## 2. End-to-End Project Pipeline

### Stage 1: Data Curation & Patient-Level Splitting
* **Datasets:**
  * **BraTS 2019:** `T1ce` (T1-weighted contrast-enhanced) scans for **HGG** and **LGG** subjects.
  * **IXI Dataset:** `T1` scans for **Healthy** control subjects.
* **Leakage-Free Splitting:** Data is split strictly at the **patient level** (`70% Train`, `15% Validation`, `15% Test`) using stratified sampling so slices from the same patient never appear across different splits.

### Stage 2: 3D Medical Image Preprocessing (`TorchIO`)
* **Intensity Normalization:** Applies per-volume **Z-score normalization** (`mean=0, std=1`) so the model learns anatomical pathology rather than scanner contrast differences between BraTS and IXI.
* **Spatial Standardization:** Crops empty background air outside the skull and resizes/resamples all volumes to `(1, 32, 112, 112)`.
* **Tensor Caching:** Preprocessed volumes are saved as `.pt` tensors on Google Drive to eliminate NIfTI disk I/O bottlenecks during training.
* **On-the-Fly Augmentation:** Applies `RandomFlip` and `RandomAffine` transformations exclusively to the training split.

### Stage 3: Model Training & Optimization (`PyTorch`)
* **Hardware Target:** Google Colab T4 GPU (16 GB VRAM).
* **Training Setup:**
  * **Loss Function:** Class-weighted `CrossEntropyLoss` to handle class imbalance.
  * **Optimizer & Scheduler:** `Adam` / `AdamW` with `ReduceLROnPlateau` or `CosineAnnealingLR`.
  * **Mixed Precision (AMP):** `torch.cuda.amp` (`FP16`) enabled to double training speed and cut memory usage.
  * **Checkpointing:** Automatically saves best model weights based on validation Macro F1-Score.

### Stage 4: Evaluation & Visual Verification
* **Quantitative Metrics:** Accuracy, Precision, Recall, Macro F1-Score, ROC-AUC curves, and Confusion Matrices across all 3 classes.
* **Qualitative Verification:** 3D Grad-CAM slice visualizations overlaying model attention onto original MRI scans.

---

## 3. Repository Structure

```text
brain-tumor-spatiotemporal-classification/
├── configs/
│   └── config.yaml              # Hyperparameters, image dimensions, and paths
├── data/
│   └── metadata.csv             # File paths, class labels (0, 1, 2), and split assignments
├── preprocessing/
│   ├── build_metadata.py        # Scans raw BraTS/IXI folders and creates stratified splits
│   └── torchio_preprocess.py    # Applies Z-score norm, crop/resize, and saves .pt tensors
├── models/
│   ├── resnet_2plus1d.py        # Modified ResNet (2+1)D for 1-channel 3D MRI
│   ├── resnet_mc3.py            # Modified ResNet Mixed Convolution (MC3)
│   └── resnet_3d.py             # Baseline ResNet 3D architecture
├── utils/
│   ├── dataset.py               # PyTorch Dataset & DataLoader with TorchIO augmentations
│   └── gradcam_3d.py            # 3D Grad-CAM heatmap extraction utility
├── train.py                     # Mixed-precision training & validation loop
├── evaluate.py                  # Test-set metrics, ROC curves, and Confusion Matrix
├── app.py                       # Gradio/Streamlit web demo for interactive inference
└── requirements.txt             # Python dependencies
```

---

## 4. Team Roles & Workload Distribution

| Member | Role | Core Responsibilities & Deliverables |
| :--- | :--- | :--- |
| **Member 1** | **Data Engineering Lead** | Download BraTS 2019 (`T1ce`) & IXI (`T1`) datasets, clean redundant modalities, generate `metadata.csv`, and execute patient-level stratified splitting (`70/15/15`). |
| **Member 2** | **3D Preprocessing & DataLoader Lead** | Implement the `TorchIO` pipeline (Z-score normalization, cropping, resizing to `32×112×112`), cache `.pt` tensors to shared Drive, and build `utils/dataset.py`. |
| **Member 3** | **Spatiotemporal Models & Training Lead** | Adapt `ResNet (2+1)D` and `ResNet MC3` for 1-channel input, build `train.py` with FP16 Mixed Precision, and train both spatiotemporal models on Colab T4. |
| **Member 4** | **Baseline, Evaluation & Explainability Lead** | Train the `ResNet 3D` baseline, run `evaluate.py` across all 3 models (Confusion Matrix, F1, ROC-AUC), generate `3D Grad-CAM` visuals, and build the final demo. |

---

## 5. Quickstart & Usage

### 1. Installation
```bash
git clone https://github.com/<your-username>/brain-tumor-spatiotemporal-classification.git
cd brain-tumor-spatiotemporal-classification
pip install torch torchvision torchio nibabel scikit-learn matplotlib seaborn gradio
```

### 2. Data Preparation & Preprocessing
```bash
# Generate metadata.csv and stratified splits
python preprocessing/build_metadata.py --brats_dir /path/to/BraTS2019 --ixi_dir /path/to/IXI

# Run TorchIO preprocessing and save cached .pt tensors
python preprocessing/torchio_preprocess.py --metadata data/metadata.csv --out_dir /path/to/processed_tensors
```

### 3. Model Training
```bash
# Train ResNet (2+1)D
python train.py --model resnet_2plus1d --epochs 50 --batch_size 8 --lr 1e-4

# Train ResNet Mixed Convolution (MC3)
python train.py --model resnet_mc3 --epochs 50 --batch_size 8 --lr 1e-4

# Train ResNet 3D Baseline
python train.py --model resnet_3d --epochs 50 --batch_size 4 --lr 1e-4
```

### 4. Evaluation & Grad-CAM Visualization
```bash
python evaluate.py --model resnet_2plus1d --weights checkpoints/resnet_2plus1d_best.pth --gradcam
```