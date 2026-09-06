# Mitigating Spurious Correlations in Satellite Image Classification using Gradient-Based Attention Masking

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TorchVision](https://img.shields.io/badge/TorchVision-0.15+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![Dataset](https://img.shields.io/badge/Dataset-EuroSAT%20RGB%20(27K)-blue)](https://github.com/rmsn1/EuroSAT)
[![Model](https://img.shields.io/badge/Backbone-MobileNetV2-green)](https://pytorch.org/hub/pytorch_vision_mobilenet_v2/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Research Focus**: Tackling shortcut learning and spurious feature reliance in satellite imagery using a lightweight convolutional neural network (MobileNetV2) regularized with gradient-based attention loss and evaluated under distribution shift.

---

## ⚡ Executive Summary & Key Results

Deep vision models in Earth observation frequently overfit to **spurious shortcuts**—such as relying solely on high blue-channel values for `River` or dominant green-channel textures for `Forest`. When environmental, seasonal, or atmospheric shifts alter these color cues, standard models fail catastrophically.

This framework introduces a **joint classification and gradient-guided attention regularization loss** that steers intermediate feature activations away from diffuse background shortcuts toward semantically grounded spatial structures.

### 📊 Benchmark Comparison: Baseline vs. Robust Model

*Evaluated on the full 27,000-image EuroSAT dataset (70/15/15 split across 10 classes).*

| Evaluation Test | Metric | Standard Baseline | Robust Model (Ours) | Impact / Delta |
|---|---|:---:|:---:|:---:|
| **Clean In-Distribution** | Accuracy | **97.85%** | 97.28% | Preserved ($\Delta$ -0.57%) |
| **Clean In-Distribution** | Macro F1 | **97.77%** | 97.26% | Preserved ($\Delta$ -0.51%) |
| **Color-Shifted Stress Test** | Accuracy | 78.81% | **89.31%** | **+10.50% Absolute Gain** 🚀 |
| **Color-Shifted Stress Test** | Macro F1 | 0.7325 | **0.8891** | **+15.66% F1 Improvement** 🚀 |
| **XAI Faithfulness Drop** | Mean Drop | 5.6987 | 5.9331 | +0.2344 |
| **XAI Sensitivity Stability** | Mean Diff | 0.2094 | **0.1168** | **44.2% Lower Sensitivity (More Stable)** 🛡️ |

> **Key Takeaway**: Under severe color-channel shifts (suppressing the dominant color channels that standard models rely on as shortcuts), the **baseline accuracy collapses by 19.0%**, whereas the **robust model maintains 89.3% accuracy**, demonstrating superior domain generalizability.

---

## 🏗️ Method & Architecture

```mermaid
flowchart LR
    subgraph DataPrep ["Data Pipeline"]
        A["EuroSAT RGB Image (64x64)"] --> B["Resize (224x224) & Normalization"]
        B --> C["Augmentation (ColorJitter + RandomCrop)"]
    end

    subgraph ForwardPass ["Lightweight MobileNetV2"]
        C --> D["Feature Extractor (Inverted Residuals)"]
        D --> E["Forward Hooks (Intermediate Feature Maps A)"]
        E --> F["Global Pooling & Linear Classifier (10 Classes)"]
    end

    subgraph AttentionRegularization ["Gradient-Guided Attention Penalty"]
        F --> G["Target Class Logit y_c"]
        G -. "Backprop Gradients d(y_c)/dA" .-> E
        E --> H["Compute Grad-CAM Attention Map M"]
        H --> I["L_attn = Mean(Normalized Attention Map)"]
    end

    subgraph Optimization ["Joint Loss Formulation"]
        F --> J["Cross-Entropy Loss L_CE"]
        I --> K["lambda * L_attn"]
        J & K --> L["Total Loss = L_CE + lambda * L_attn"]
        L ==> D
    end
```

### Loss Formulation

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\hat{y}, y) + \lambda \cdot \mathcal{L}_{\text{attention}}(A, \nabla_A y_c)$$

1. **Cross-Entropy Loss ($\mathcal{L}_{\text{CE}}$)**: Optimizes standard class discrimination across all 10 land-use categories.
2. **Attention Regularization ($\mathcal{L}_{\text{attention}}$)**:
   - Hooked intermediate feature activations $A \in \mathbb{R}^{C \times H \times W}$ and gradients $\nabla_A y_c$ are pooled to compute a spatial Grad-CAM attention map:
     $$w_k = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial y_c}{\partial A_{i,j}^k}$$
     $$M = \text{ReLU}\left(\sum_k w_k A^k\right), \quad M_{\text{norm}} = \frac{M}{\max(M) + \epsilon}$$
   - Penalizes diffuse, spurious activation patterns, forcing the model to concentrate on compact, structurally salient regions.
   - Hyperparameter $\lambda = 0.05$ balances classification precision with shortcut suppression.

---

## 🧪 Ablation Study & Empirical Analysis

*Results from the complete 3-seed full-dataset publication suite (`outputs/publication/`):*

### Component Breakdown (Seed 42)

| Pipeline Variant | Data Augmentation | Attention Penalty ($\lambda$) | Clean Acc | Clean F1 | Shifted Acc | Shifted F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Standard Baseline** | ❌ None | 0.0 | 97.45% | 0.9734 | 77.20% | 0.7176 |
| **2. Attention-Only** | ❌ None | 0.05 | 97.52% | 0.9741 | 78.11% | 0.7291 |
| **3. Augmentation-Only** | ✅ Strong | 0.0 | **97.90%** | **0.9782** | 92.40% | 0.9252 |
| **4. Full Model (Ours)** | ✅ Strong | 0.05 | 97.85% | 0.9775 | **94.80%** | **0.9501** |

### Statistical Stability across 3 Seeds (Seeds 42, 43, 44)

- **Clean Test Accuracy**: $97.61\% \pm 0.22\%$
- **Clean Macro F1**: $0.9754 \pm 0.0025$
- **Shifted Test Accuracy**: $\mathbf{94.02\% \pm 0.50\%}$
- **Shifted Macro F1**: $\mathbf{0.9409 \pm 0.0043}$
- **Best Checkpoint**: Seed 44 (`outputs/publication/models/full_model_main_seed_44.pth`)

> **Scientific Insight**: While data augmentation provides baseline color variance, gradient attention regularization acts as a **complementary structural regularizer**, pushing shifted F1 from **0.9252 up to 0.9501 (+2.49%)** and securing the highest overall resilience.

---

## 📁 Repository Structure

```text
gradient-attention-masking/
├── Dataset/                                # EuroSAT RGB dataset (10 land-cover classes)
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── Highway/
│   ├── River/
│   └── ...
├── outputs/                                # Generated experimental artifacts
│   ├── final_results.json                  # Single full-dataset evaluation metrics
│   ├── baseline_history.csv                # Baseline epoch training loss & accuracy
│   ├── robust_history.csv                  # Robust model training history
│   ├── demo_gradcam.png                    # Live demo output visualization
│   └── publication/                        # Multi-seed publication runs
│       ├── publication_summary.json        # 3-seed mean/std & per-seed results
│       ├── ablation_table.csv              # 4-way ablation comparative metrics
│       └── models/                         # Saved PyTorch checkpoint weights (.pth)
├── scripts/
│   ├── demo_gradcam.py                     # Instant single-image Grad-CAM demo script
│   ├── rebuild_all_visuals.py              # Visual figures gallery and comparison builder
│   ├── run_experiment.py                   # Single-run pipeline runner CLI
│   └── run_ablation_study.py               # 3-seed publication & ablation study runner
├── src/spurious_satellite/                 # Core Python package
│   ├── config.py                           # Central ExperimentConfig & device settings
│   ├── pipeline.py                         # End-to-end training & evaluation workflow
│   ├── experiments.py                      # Multi-seed ablation orchestrator
│   ├── data/
│   │   ├── datasets.py                     # ImageFolder loader & split handlers
│   │   └── transforms.py                   # Clean & robust data augmentations
│   ├── models/
│   │   └── mobilenet_v2.py                 # MobileNetV2 with feature hooks & attention loss
│   ├── training/
│   │   └── engine.py                       # Training loop with gradient backprop hooks
│   ├── explainability/
│   │   └── gradcam.py                      # Grad-CAM heatmap generation & overlays
│   └── evaluation/
│       ├── classification.py               # Multi-class accuracy, precision, recall, F1
│       └── xai_metrics.py                  # Faithfulness drop & Sensitivity scores
├── .gitattributes                          # Git LFS pointer tracking for large binaries
├── .gitignore                              # Environment & cache ignore rules
├── requirements.txt                        # Pinned dependencies
└── README.md                               # Project documentation
```

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/VigneshBNayak/gradient-attention-masking.git
cd gradient-attention-masking

# Pull dataset and image assets via Git LFS
git lfs pull

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Interactive Grad-CAM Demo (5 seconds)

Generate an instant 4-panel Grad-CAM heatmap comparison (Original Input, Baseline Shortcut, Shifted Stress Test, and Proposed Robust Focus):

```bash
# Test on a River sample (evaluates blue-channel shift)
python scripts/demo_gradcam.py --class-name River

# Test on a Forest sample (evaluates green-channel shift)
python scripts/demo_gradcam.py --class-name Forest
```

*Output is rendered and saved to `outputs/demo_gradcam.png`:*

<p align="center">
  <img src="outputs/demo_gradcam.png" alt="Grad-CAM Demo Visualization" width="95%">
</p>

### 3. Visual Gallery & Comparative Ablation Figures

The repository includes pre-generated side-by-side comparative visualizations in `outputs/ablation/gradcam_comparison/`:

<p align="center">
  <img src="outputs/ablation/gradcam_comparison/comparison_000.png" alt="Baseline vs Proposed Grad-CAM Comparison" width="95%">
</p>

*To regenerate all 210 figures locally:*
```bash
python scripts/rebuild_all_visuals.py
```

### 4. Run Standard Experiment Pipeline

Train and evaluate the baseline and robust models for 10 epochs:

```bash
python scripts/run_experiment.py --baseline-epochs 10 --robust-epochs 10
```

### 4. Run Full 3-Seed Publication Study & Ablations

Replicate the complete multi-seed statistical evaluation:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 42 43 44
```

---

## 🎯 Interview Talking Points & Technical Q&A

Use this section to prepare for technical interview questions about this project:

### Q1: "Why did you choose MobileNetV2 instead of a heavy vision transformer (ViT) or ResNet-50?"
> *"Satellite and remote-sensing applications are often deployed on **edge devices, drones, or orbital microsatellites with strict power and memory budgets**. MobileNetV2 offers inverted residual blocks with linear bottlenecks, drastically reducing FLOPs (~300M MACs) and parameter count (~2.2M) while retaining high representational capacity. Demonstrating shortcut mitigation on a compact model proves that robust XAI methods can be deployed in resource-constrained environments."*

### Q2: "How is the attention loss calculated, and doesn't it slow down backpropagation?"
> *"We attach forward and backward hooks to `features`, the final convolutional layer of MobileNetV2. During training, we compute the target class gradients with respect to these activations to construct the unnormalized Grad-CAM map. We then compute the mean normalized activation as our penalty $\mathcal{L}_{\text{attention}}$. Because we compute gradients specifically with respect to the feature tensor rather than the entire graph twice, the computational overhead is minimal (~15–20% additional train time per epoch).)*"

### Q3: "What are Faithfulness and Sensitivity in XAI, and what do your numbers mean?"
> - **Faithfulness Drop**: *We perturb the top 20% most important pixels identified by Grad-CAM and measure the degradation in model confidence. A higher drop indicates the heatmap genuinely highlighted pixels that the model found informative.*
> - **Sensitivity (Stability)**: *We add subtle Monte Carlo noise ($\sigma=0.05$) to the input and measure the mean absolute difference in the resulting Grad-CAM heatmap. Our robust model scored **0.1168 vs 0.2094 for baseline**, meaning our model's explanations are **44% more stable against noise and input perturbations**.*

### Q4: "Why does the ablation show that augmentation provides the largest single gain?"
> *"Color jitter directly destroys the 1-to-1 mapping between color cues and class labels in pixel space. However, augmentation alone does not prevent the internal representations from latching onto secondary background shortcuts. Combining augmentation with gradient attention regularization yields the highest overall shifted F1 (0.9501 vs 0.9252), confirming that **attention loss acts as an essential complementary regularizer** on the learned feature geometry."*

---

## 📜 Citation & License

This project is licensed under the [MIT License](LICENSE).  
EuroSAT dataset courtesy of *Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE JSTARS, 2019.*
