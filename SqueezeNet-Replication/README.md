# Replicating SqueezeNet: AlexNet-Level Accuracy with 50× Fewer Parameters

A standalone PyTorch implementation and 2 × 2 factorial reproducibility study of **SqueezeNet v1.0** (Iandola et al., *arXiv:1602.07360*, 2016) evaluated on the **ImageNette** benchmark.

## Overview
Deploying deep convolutional neural networks on embedded robotics platforms and edge hardware requires balancing accuracy against parameter count and memory footprint. This project implements SqueezeNet v1.0 from scratch in PyTorch—including its **Fire modules** (1×1 squeeze convolutions followed by parallel 1×1 and 3×3 expand layers) and **conditional identity residual bypass connections**—and evaluates two architectural variants across two training recipes:
1. **Paper Recipe:** SGD (`lr = 0.04`, `momentum = 0.9`) with linear learning rate decay over 40 epochs.
2. **Modern Recipe:** AdamW (`lr = 1e-3`) with cosine annealing schedule and label smoothing (`ε = 0.1`) over 40 epochs.

## Key Results (ImageNette Validation Set)

| Model / Training Recipe | Top-1 Acc | Top-5 Acc | Macro F1 | Parameters | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vanilla + SGD (Paper)** | 10.68% | 49.61% | 0.0193 | 740,554 | 2.84 MB |
| **Bypass + SGD (Paper)** | 9.86% | 49.27% | 0.0179 | 740,554 | 2.84 MB |
| **Vanilla + AdamW (Modern)** | 77.91% | 97.22% | 0.7788 | 740,554 | 2.84 MB |
| **Bypass + AdamW (Modern)** | **81.32%** | **97.68%** | **0.8130** | **740,554** | **2.84 MB** |

### Key Findings
* **Architectural Bypass Gain:** Under the modern AdamW recipe, adding simple residual bypass connections around Fire modules 3, 5, 7, and 9 improves Top-1 validation accuracy by **+3.41 percentage points** (`77.91%` → `81.32%`) and Top-5 accuracy to **97.68%** with zero extra parameters—directionally matching the `+2.9 pp` gain reported in the original paper.
* **Reproducibility & Optimization Diagnosis:** The original paper's aggressive SGD schedule (`lr = 0.04` with linear decay) fails to converge on the smaller 9,469-image ImageNette dataset due to rapid early learning-rate decay and gradient instability, whereas AdamW with cosine annealing and label smoothing achieves smooth, stable convergence.

## Repository Structure
```text
├── src/
│   ├── model.py              # FireModule and SqueezeNetReplication PyTorch definitions
│   └── train.py              # 2 × 2 factorial training, evaluation, and logging script
├── notebooks/
│   └── squeezenet_replication.ipynb  # Complete Kaggle T4 GPU experiment notebook
├── results/
│   └── summary_4way.json     # Quantitative metrics across all 4 experimental runs
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the 2 × 2 Factorial Experiments
```bash
python src/train.py --data_dir /path/to/imagenette --epochs 40 --batch_size 64 --out_dir ./squeezenet_outputs
```

## Reference
* Iandola, F. N., Han, S., Moskewicz, M. W., Ashraf, K., Dally, W. J., & Keutzer, K. (2016). *SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size*. arXiv:1602.07360.
