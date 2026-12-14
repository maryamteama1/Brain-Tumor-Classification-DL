# Brain-Tumor-Classification-DL

4-class Brain Tumor MRI classification (`glioma`, `meningioma`, `notumor`, `pituitary`) in PyTorch using the Masoud Nickparvar Brain Tumor MRI Dataset from Hugging Face (`BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset`).

## Project Structure

- `src/dataset.py` - Image loading, in-memory MD5 deduplication, stratified 80/20 Train/Val split (`seed=42`), transforms, and PyTorch `DataLoader`s
- `src/eda.py` - Exploratory data analysis script saving class counts, sample MRI grid, and image dimension stats to `outputs/eda/`
- `src/models.py` - Small CNN baseline, ResNet18, and EfficientNet-B0 architectures
- `src/train.py` - Training loop, early stopping, and augmentation ablation study
- `src/evaluate.py` - Test metrics and robustness stress testing
- `src/gradcam.py` - Grad-CAM visualization utilities
- `app.py` - Gradio inference demo
- `project.ipynb` - Main Google Colab notebook connecting all modules
- `requirements.txt` - Python dependencies

## Team Roles

- **Member 1:** Data loading, MD5 deduplication, stratified Train/Val split, PyTorch `DataLoader`s, and EDA (`src/dataset.py`, `src/eda.py`, `project.ipynb`)
- **Member 2:** Models and Gradio demo app (`src/models.py`, `app.py`)
- **Member 3:** Training loop, early stopping, and ablation study (`src/train.py`)
- **Member 4:** Evaluation metrics, stress test, and Grad-CAM (`src/evaluate.py`, `src/gradcam.py`)

## Running on Google Colab

1. Open `project.ipynb` in Google Colab and select a GPU runtime.
2. Run the setup cell to clone this repository and install `requirements.txt`.
3. Run the dataset download cell to fetch `Training/` and `Testing/` from Hugging Face into `data/`.
4. Run the remaining sections in order for data loading, EDA, training, and evaluation.
