# 🔍 Industrial Anomaly Detection with PatchCore

> Zero-shot defect detection for manufacturing quality control using deep learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎥 Live Demo

![Gradio Demo](outputs/visualizations/gradio_demo.gif)

*Interactive anomaly detection with real-time heatmap visualization and confidence scoring*

---

## 🎯 Overview

This project implements **PatchCore** for unsupervised anomaly detection on the **MVTec AD dataset**. 
The model trains exclusively on normal samples and successfully detects never-before-seen defects across 5 industrial categories.

**The Challenge:** Traditional ML requires labeled defect samples, but in manufacturing, defects are rare and expensive to collect.

**The Solution:** PatchCore learns what "normal" looks like and flags deviations—no defect examples needed during training.

### 🏆 Key Results

- **91.99% average AUROC** across all categories
- **100% AUROC** on leather defect detection (perfect!)
- **94.26% pixel-level AUROC** for precise defect localization
- **~0.5s inference** per image (production-ready)

## 📊 Performance Summary

| Category    | Image AUROC | Pixel AUROC | Precision | Recall | F1 Score |
|-------------|-------------|-------------|-----------|--------|----------|
| Carpet      | **98.52%**  | 98.77%      | 98.80%    | 92.13% | 95.35%   |
| Leather     | **100.00%** | 99.13%      | 100.00%   | 98.91% | 99.45%   |
| Metal Nut   | **97.65%**  | 95.94%      | 100.00%   | 94.62% | 97.24%   |
| Pill        | **79.30%**  | 93.73%      | 93.28%    | 78.72% | 85.38%   |
| Transistor  | **86.42%**  | 83.68%      | 69.57%    | 80.00% | 74.42%   |
| **Average** | **91.99%**  | **94.25%**  | **92.33%**| **88.88%** | **90.37%** |

## 🎮 Try It Yourself

This project includes a **Gradio web interface** for real-time anomaly detection with visual feedback.

### Launch the Demo
```cmd
# Navigate to project directory
cd mvtec-anomaly-detection

# Launch Jupyter
jupyter notebook

# Open mvtech_project.ipynb
# Scroll to "Gradio Interactive Demo" section (near the end)
# Run the cell with: demo.launch(share=True)
```

The demo will open in your browser at `http://127.0.0.1:7860`

### Demo Features

- 📤 **Upload any image** from the 5 supported categories
- 🎚️ **Adjust detection threshold** (sensitivity control)
- 🔍 **View anomaly heatmap** (shows WHERE defects are located)
- 📊 **Get confidence scores** and detection decisions
- 🎨 **Interactive overlay** visualization

### Supported Categories

- 🧵 **Carpet** (textile defects: holes, cuts, color variations)
- 👜 **Leather** (surface defects: cuts, folds, pokes, glue)  
- 🔩 **Metal Nut** (structural defects: bent, scratches, color)
- 💊 **Pill** (pharmaceutical defects: cracks, contamination, color)
- ⚡ **Transistor** (electronic component defects: bent leads, damaged case)

### Example Usage

1. Select a category (e.g., "pill")
2. Upload a test image
3. Click "🔍 Detect Anomalies"
4. View results:
   - ✅ **Normal** (score < threshold) → Pass quality control
   - 🚨 **Anomaly** (score > threshold) → Flag for manual inspection

### Why This Demo Matters

This interface demonstrates **production-readiness**:
- ⚡ Real-time inference (~0.5s per image)
- 👥 User-friendly for non-technical operators
- 🏭 Deployable to manufacturing floor
- 🎯 Interpretable results (heatmaps show defect locations)
- 🔧 Configurable thresholds for different quality standards

## 🚀 Quick Start

### Prerequisites

- **Windows 10/11** (or Linux/macOS)
- **Python 3.10+**
- **8GB RAM minimum** (16GB recommended)
- **10GB free disk space**

### Installation

**Using Anaconda (Recommended for Windows):**
```cmd
# Clone repository
git clone https://github.com/YOUR_USERNAME/mvtec-anomaly-detection.git
cd mvtec-anomaly-detection

# Create and activate environment
conda env create -f environment.yml
conda activate mvtec-anomaly

# Verify installation
python -c "import torch; print('PyTorch', torch.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

**Using pip:**
```cmd
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

1. **Download MVTec AD dataset** from [official website](https://www.mvtec.com/company/research/datasets/mvtec-ad)
2. **Extract** using [7-Zip](https://www.7-zip.org/) (Windows) or `tar` (Linux/macOS)
3. **Place** the `mvtec_ad` folder in the project root

Expected structure:
```
mvtec-anomaly-detection/
├── mvtec_ad/
│   ├── carpet/
│   ├── leather/
│   ├── metal_nut/
│   ├── pill/
│   └── transistor/
├── mvtech_project.ipynb
├── requirements.txt
└── README.md
```

### Run the Project

**IMPORTANT:** Launch Jupyter from the project directory:
```cmd
# Navigate to project directory FIRST
cd mvtec-anomaly-detection

# Launch Jupyter
jupyter notebook

# Open mvtech_project.ipynb
# Run: Kernel → Restart & Run All
```

**Runtime:** 15-30 minutes (CPU) or 5-10 minutes (GPU)

## 🧠 Methodology

### PatchCore Algorithm
```
Training Phase:
1. Extract multi-scale features from normal images (WideResNet50 layers 2 & 3)
2. Create patch-level embeddings (1536-dimensional vectors)
3. Build memory bank of "normal" patterns
4. Apply coreset subsampling (10%) for efficiency

Inference Phase:
1. Extract features from test image
2. Compute k-NN distances to memory bank (k=9)
3. Generate anomaly scores per patch
4. Classify: score > threshold → ANOMALY
```

### Architecture Diagram
```
┌─────────────────────────────────┐
│    Input Image (224×224×3)      │
└─────────────────────────────────┘
              ↓
┌─────────────────────────────────┐
│  WideResNet50 (Pre-trained)     │
│  ├─ Layer 2 → 512×28×28         │
│  └─ Layer 3 → 1024×14×14        │
└─────────────────────────────────┘
              ↓
┌─────────────────────────────────┐
│  Concatenate → 1536×28×28       │
│  Reshape → 784 patches × 1536   │
└─────────────────────────────────┘
         ↓                ↓
    TRAINING         INFERENCE
         ↓                ↓
   Memory Bank    k-NN Distance
   (Normal only)   Computation
         ↓                ↓
    Coreset          Anomaly
   Sampling           Scores
```

### Key Hyperparameters

| Parameter    | Value           | Purpose                           |
|--------------|-----------------|-----------------------------------|
| Backbone     | WideResNet50    | Pre-trained feature extraction    |
| Layers       | 2 & 3           | Multi-scale features              |
| Image Size   | 224×224         | Input resolution                  |
| Feature Dim  | 1536            | Concatenated channels (512+1024)  |
| k-Neighbors  | 9               | Anomaly scoring                   |
| Coreset %    | 10%             | Memory reduction (90% savings)    |

## 📁 Project Structure
```
mvtec-anomaly-detection/
│
├── mvtech_project.ipynb       # Main notebook (all code)
│
├── requirements.txt           # Python dependencies (pip)
├── environment.yml            # Conda environment spec
├── .gitignore                 # Git ignore rules
├── LICENSE                    # MIT License
├── README.md                  # This file
│
├── mvtec_ad/                  # Dataset (download separately)
│   ├── carpet/
│   ├── leather/
│   ├── metal_nut/
│   ├── pill/
│   └── transistor/
│
└── outputs/                   # Generated during execution
    ├── visualizations/        # Charts and plots (16 PNG/GIF files)
    ├── results/               # Metrics CSV files
    └── memory_banks/          # Trained models (~100-130 MB each)
```

## 💡 Key Insights

### What Works Well ✅

**Texture Defects (Carpet, Leather): 97-100% AUROC**
- Large, obvious defects like holes and cuts
- Consistent backgrounds make anomalies stand out
- Leather achieves perfect 100% detection rate

**Object Defects (Metal Nut): 97.65% AUROC**
- Clear structural changes (bent, flipped, scratched)
- Well-defined object boundaries
- Excellent precision (100%) - no false alarms

### Challenging Cases ⚠️

**Logical Defects (Pill): 79.30% AUROC**
- Score overlap between normal (3.8-5.0) and some defects (4.0-4.8)
- Subtle faulty imprints hard to distinguish from normal variations
- Multiple defect types (7 total) with varying characteristics
- **Improvement ideas:** Attention mechanisms, texture-specific features, ensemble methods

**Complex Objects (Transistor): 86.42% AUROC**
- Positioning variance in normal samples causes false positives
- Multiple components (leads, case, markings) create complex feature space
- **Improvement ideas:** Alignment preprocessing, per-defect thresholds, active learning

### Business Impact

| Metric           | Value     | Meaning                                                    |
|------------------|-----------|------------------------------------------------------------|
| **Precision**    | 92.33%    | Out of 100 alarms, ~92 are real defects (low false alarm) |
| **Recall**       | 88.88%    | Catches ~89 out of 100 actual defects                      |
| **Inference**    | 0.5s      | Can inspect 120 products per minute                        |
| **Memory**       | ~130 MB   | Fits on edge devices (Raspberry Pi, industrial PC)         |

## 🔬 Failure Analysis

The project includes detailed failure analysis showing:
- **Per-defect type breakdown** of missed detections
- **Score distribution analysis** revealing overlap zones
- **Visual examples** of false negatives and false positives
- **Concrete improvement suggestions** based on error patterns

Key findings:
- Pills: `faulty_imprint` and `crack` types are hardest (subtle variations)
- Transistor: Normal positioning variance triggers 14 false alarms
- Separation metric (Cohen's d): 2.5+ for easy categories, <1.5 for challenging ones

## 📚 References

**PatchCore Paper:**
- Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022
- Paper: https://arxiv.org/abs/2106.08265

**MVTec AD Dataset:**
- Bergmann et al., "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019
- Website: https://www.mvtec.com/company/research/datasets/mvtec-ad

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MVTec Software GmbH** for the MVTec AD dataset
- **Karsten Roth et al.** for the PatchCore algorithm
- **PyTorch Team** for the deep learning framework

## 👤 Author

**Victoria Shapira**  
Machine Learning Engineer / Data Scientist

- 📧 Email: [victoriya.shapira@gmail.com](mailto:victoriya.shapira@gmail.com)
- 💼 LinkedIn: [linkedin.com/in/victoria-shapira-006849156](https://linkedin.com/in/victoria-shapira-006849156)
- 💻 GitHub: [@VickyShapira](https://github.com/VickyShapira)

---

**⭐ If you found this project helpful, please consider starring the repository!**

*Keywords: Industrial Anomaly Detection | Computer Vision | Deep Learning | PatchCore | Manufacturing Quality Control | Unsupervised Learning | MVTec AD | PyTorch | Zero-Shot Detection*
