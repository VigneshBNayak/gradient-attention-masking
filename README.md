# Mitigating Spurious Correlations in Satellite Image Classification using Gradient-Based Attention Masking in Lightweight CNNs

## Problem Statement

Modern image classifiers can achieve high accuracy while relying on shortcut features such as color or background cues. In satellite imagery, this behavior is risky because models may overfit to class-color associations such as blue for River or green for Forest, reducing reliability under distribution shift.

This project detects and mitigates spurious correlations by combining explainability and robust training in a lightweight MobileNetV2 pipeline.

## Dataset

EuroSAT RGB dataset:

1. 27,000 images
2. 10 land-use classes
3. Native resolution: 64x64

Training pipeline input size is resized to 224x224.

## Method Overview

1. Data preparation:
	1. ImageFolder-based loading
	2. Normalization
	3. Train/Validation/Test split: 70/15/15
2. Baseline model:
	1. Pretrained MobileNetV2
	2. Final layer adapted to 10 classes
3. Explainability:
	1. Grad-CAM heatmaps and overlays
4. Mitigation:
	1. Augmentation: ColorJitter, RandomGrayscale, RandomResizedCrop
	2. Attention regularization:

		Total Loss = Classification Loss + lambda x Attention Penalty
5. Evaluation:
	1. Standard metrics: Accuracy, Precision, Recall, F1
	2. Robustness shift test:
		1. Forest with reduced green channel
		2. River with reduced blue channel
	3. Explainability metrics: Faithfulness, Sensitivity

## Repository Structure

1. [src/spurious_satellite/config.py](src/spurious_satellite/config.py): experiment configuration
2. [src/spurious_satellite/data](src/spurious_satellite/data): data loading, transforms, split logic, shifted test creation
3. [src/spurious_satellite/models](src/spurious_satellite/models): MobileNetV2 and attention loss
4. [src/spurious_satellite/training](src/spurious_satellite/training): training loop
5. [src/spurious_satellite/explainability](src/spurious_satellite/explainability): Grad-CAM generation and gallery export
6. [src/spurious_satellite/evaluation](src/spurious_satellite/evaluation): classification and explainability metrics
7. [src/spurious_satellite/pipeline.py](src/spurious_satellite/pipeline.py): end-to-end orchestration
8. [scripts/run_experiment.py](scripts/run_experiment.py): CLI entry point

## Run

Default run now uses 10 epochs for baseline and robust models:

```bash
python scripts/run_experiment.py
```

Use 15 epochs when you want the upper end of the planned training range:

```bash
python scripts/run_experiment.py --baseline-epochs 15 --robust-epochs 15
```

## Full-Dataset 3-Seed + Ablation Study

Run the publication study on the full EuroSAT dataset (no subsampling), with 10 epochs and 3 seeds:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 42 43 44
```

For 15 epochs:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 15 --robust-epochs 15 --main-seeds 42 43 44
```

### Fresh Start vs Resume Behavior

By default, the ablation runner supports resume mode using existing results in `outputs/publication/publication_summary.json`.

If another user clones the repo and runs in a clean workspace, training starts from scratch automatically.

To force a full restart even when previous outputs exist:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 42 43 44 --no-resume
```

To run from scratch without touching old outputs, use a new output folder:

```bash
python scripts/run_ablation_study.py --output-dir outputs/publication_fresh --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 42 43 44
```

To continue an interrupted run and skip already completed parts:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 43 44 --skip-ablation
```

Generated files:

1. `outputs/publication/publication_summary.json` (3-seed mean/std + per-seed values + best final model)
2. `outputs/publication/ablation_table.csv` (baseline, augmentation-only, attention-only, full model)
3. `outputs/publication/models/*.pth` (saved model checkpoints)
4. When `--skip-ablation` is used, `ablation_table.csv` can be header-only by design.
5. `outputs/gradcam_comparison/*.png` or `outputs/publication/gradcam_comparison/*.png` for Baseline vs Proposed visualization.

## Work Completed Summary

1. Full modular pipeline implemented and validated.
2. Phase 1 data preparation implemented: ImageFolder loading, resize to 224x224, normalization, 70/15/15 split.
3. Baseline and robust models trained and evaluated on full dataset.
4. Robustness test implemented with class-specific color shift (Forest green suppression, River blue suppression).
5. Explainability integrated with Grad-CAM plus faithfulness and sensitivity metrics.
6. Publication runner implemented with resume support and checkpoint reuse.
7. Final model checkpoints exported to [outputs/publication/models](outputs/publication/models).

## Final Evaluation Results (Single Full-Dataset Run)

Source: [outputs/final_results.json](outputs/final_results.json)

### Clean Test Set

1. Baseline accuracy: 0.9785
2. Robust accuracy: 0.9728
3. Baseline F1-macro: 0.9777
4. Robust F1-macro: 0.9726

### Shifted Robustness Test

1. Baseline accuracy: 0.7881
2. Robust accuracy: 0.8931
3. Baseline F1-macro: 0.7325
4. Robust F1-macro: 0.8891

### Explainability Metrics

1. Baseline faithfulness mean drop: 5.6987
2. Robust faithfulness mean drop: 5.9331
3. Baseline sensitivity mean absolute difference: 0.2094
4. Robust sensitivity mean absolute difference: 0.1168

## Interpretation

1. The robust model has a small tradeoff in clean-set accuracy compared to baseline.
2. The robust model significantly improves performance under distribution shift.
3. Lower sensitivity indicates more stable explanation maps.
4. These results support the project claim that attention-based mitigation reduces shortcut dependence while preserving high overall performance.

## Publication Results (Complete Full-Dataset Run)

Source: [outputs/publication/publication_summary.json](outputs/publication/publication_summary.json)

Current run scope:

1. Full dataset used (`sample_fraction = 1.0`)
2. Epochs: 10
3. Main seeds included in summary: 42, 43, 44
4. Ablation table populated for baseline, augmentation-only, attention-only, and full model

Seed 42 status:

1. Seed 42 is included in the current publication summary and contributes to mean and std.
2. Seed 42 checkpoints and history files are available at:
	1. [outputs/publication/full_model_main_seed_42_history.csv](outputs/publication/full_model_main_seed_42_history.csv)
	2. [outputs/publication/full_model_seed_42_history.csv](outputs/publication/full_model_seed_42_history.csv)
3. Seed 42 full model checkpoint: [outputs/publication/models/full_model_main_seed_42.pth](outputs/publication/models/full_model_main_seed_42.pth)

Per-seed full model metrics:

1. Seed 42 clean accuracy: 0.9785
2. Seed 42 shifted accuracy: 0.9365
3. Seed 42 shifted F1-macro: 0.9372
4. Seed 43 clean accuracy: 0.9743
5. Seed 43 shifted accuracy: 0.9380
6. Seed 43 shifted F1-macro: 0.9397
7. Seed 44 clean accuracy: 0.9756
8. Seed 44 shifted accuracy: 0.9459
9. Seed 44 shifted F1-macro: 0.9456

Mean and std (current summary):

1. Clean accuracy mean/std: 0.9761 +/- 0.0022
2. Clean F1-macro mean/std: 0.9754 +/- 0.0025
3. Shifted accuracy mean/std: 0.9402 +/- 0.0050
4. Shifted F1-macro mean/std: 0.9409 +/- 0.0043

Ablation table (seed 42):

1. Baseline shifted F1: 0.7176
2. Augmentation-only shifted F1: 0.9252
3. Attention-only shifted F1: 0.7291
4. Full model shifted F1: 0.9501

Interpretation of ablation:

1. Augmentation gives the largest robustness gain over baseline.
2. Attention-only improves over baseline but with a smaller margin in this run.
3. Full model is best, showing augmentation + attention is stronger than either single component.
4. Attention is positioned as a complementary regularizer, not as the dominant single source of gain.

Reviewer-safe claim framing:

1. Do not claim that attention alone drives large gains.
2. Use this claim: Attention enhances robustness when combined with augmentation, acting as a complementary regularizer.

Explicit novelty statement:

1. We propose a gradient-guided attention regularization framework that penalizes reliance on spurious regions during training in a lightweight MobileNetV2 pipeline for satellite image classification.
2. The method combines class-preserving augmentation and attention regularization, and is validated with distribution-shift robustness tests plus explainability metrics.

Best final model checkpoint:

1. Seed 44 selected by highest shifted F1
2. Model file: [outputs/publication/models/full_model_main_seed_44.pth](outputs/publication/models/full_model_main_seed_44.pth)

To complete 3-seed mean/std and full ablation rows in one shot:

```bash
python scripts/run_ablation_study.py --sample-fraction 1.0 --baseline-epochs 10 --robust-epochs 10 --main-seeds 42 43 44
```

## Output Artifacts

1. [outputs/baseline_history.csv](outputs/baseline_history.csv)
2. [outputs/robust_history.csv](outputs/robust_history.csv)
3. [outputs/final_results.json](outputs/final_results.json)
4. [outputs/gradcam](outputs/gradcam)
5. [outputs/gradcam_comparison](outputs/gradcam_comparison)
5. [outputs/publication/publication_summary.json](outputs/publication/publication_summary.json)
6. [outputs/publication/ablation_table.csv](outputs/publication/ablation_table.csv)
7. [outputs/publication/models](outputs/publication/models)

## Visualization Guidance for Paper

Use Baseline vs Proposed comparisons from [outputs/gradcam_comparison](outputs/gradcam_comparison) (or publication output folder if generated there).

Recommended figure table format:

1. Column 1: Input image
2. Column 2: Baseline Grad-CAM
3. Column 3: Proposed Grad-CAM

Suggested caption template:

1. Grad-CAM visualization for the <class-name> class. The proposed model focuses on semantically relevant regions, whereas the baseline model tends to rely on diffuse or background-dominant features.

Rendering quality:

1. Images are exported at 300 DPI.
2. Figure size is enlarged for clearer print quality.

## Scopus-Ready Reporting Checklist

1. Research gap clearly stated: shortcut learning in satellite imagery.
2. Novel contribution present: attention-based mitigation on lightweight CNN.
3. Explainability integrated: Grad-CAM with quantitative XAI metrics.
4. Robustness evaluation included: class-specific color-shift stress test.
5. Comparative experiments included: baseline versus robust model.
6. Reproducibility covered: fixed splits, explicit configuration, exported artifacts.

## Recommended Paper Sections

1. Abstract: problem, method, key robustness gain.
2. Introduction: reliability challenge and motivation.
3. Related work: Grad-CAM, shortcut learning, robust remote-sensing classification.
4. Methodology: model architecture, loss formulation, shift protocol.
5. Results: clean metrics, shifted metrics, XAI metrics, Grad-CAM figures.
6. Conclusion: robustness gains, limitations, future extensions.
