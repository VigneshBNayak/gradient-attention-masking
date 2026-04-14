import json
from pathlib import Path

from spurious_satellite.config import DEVICE, ExperimentConfig
from spurious_satellite.data import (
    CleanImageFolder,
    IndexedTransformSubset,
    build_transforms,
    choose_dataset_root,
    is_valid_file,
    make_loaders,
    split_indices,
)
from spurious_satellite.evaluation import evaluate_model, explainability_metrics
from spurious_satellite.explainability import save_gradcam_before_after, save_gradcam_gallery
from spurious_satellite.models import MobileNetV2WithHooks
from spurious_satellite.training import train_model
from spurious_satellite.utils.io_utils import save_history_csv, save_json, set_seed


def run_pipeline(config: ExperimentConfig) -> None:
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running on device: {DEVICE}")

    dataset_root = choose_dataset_root(config.data_dir)
    print(f"Using dataset root: {dataset_root}")

    base_dataset = CleanImageFolder(
        root=str(dataset_root),
        transform=None,
        is_valid_file=lambda path: is_valid_file(path, config.valid_extensions),
    )

    class_names = base_dataset.classes
    class_to_idx = base_dataset.class_to_idx
    num_classes = len(class_names)

    print(f"Classes found ({num_classes}): {class_names}")
    print(f"Total filtered images: {len(base_dataset)}")

    train_indices, val_indices, test_indices = split_indices(len(base_dataset), seed=config.seed)
    print(
        f"Split sizes -> train: {len(train_indices)}, "
        f"val: {len(val_indices)}, test: {len(test_indices)}"
    )

    train_baseline_tf, train_robust_tf, eval_tf = build_transforms(
        image_size=config.image_size,
        mean=config.mean,
        std=config.std,
    )

    baseline_train_loader, val_loader, test_loader, shifted_test_loader = make_loaders(
        base_dataset=base_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        train_transform=train_baseline_tf,
        eval_transform=eval_tf,
        class_to_idx=class_to_idx,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )

    robust_train_loader, _, robust_test_loader, robust_shifted_test_loader = make_loaders(
        base_dataset=base_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        train_transform=train_robust_tf,
        eval_transform=eval_tf,
        class_to_idx=class_to_idx,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )

    print("\nTraining baseline model (MobileNetV2)...")
    baseline_model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)
    baseline_history = train_model(
        model=baseline_model,
        train_loader=baseline_train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        epochs=config.baseline_epochs,
        learning_rate=config.learning_rate,
        device=DEVICE,
        lambda_attention=0.0,
    )

    print("\nTraining robust model (augmentation + attention regularization)...")
    robust_model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)
    robust_history = train_model(
        model=robust_model,
        train_loader=robust_train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        epochs=config.robust_epochs,
        learning_rate=config.learning_rate,
        device=DEVICE,
        lambda_attention=config.lambda_attention,
    )

    print("\nEvaluating baseline model...")
    baseline_clean = evaluate_model(baseline_model, test_loader, num_classes, DEVICE)
    baseline_shift = evaluate_model(baseline_model, shifted_test_loader, num_classes, DEVICE)

    print("Evaluating robust model...")
    robust_clean = evaluate_model(robust_model, robust_test_loader, num_classes, DEVICE)
    robust_shift = evaluate_model(robust_model, robust_shifted_test_loader, num_classes, DEVICE)

    print("\nComputing explainability metrics...")
    test_eval_subset = IndexedTransformSubset(base_dataset, test_indices, transform=eval_tf)

    baseline_xai = explainability_metrics(
        model=baseline_model,
        dataset=test_eval_subset,
        device=DEVICE,
        n_samples=config.xai_metric_samples,
    )
    robust_xai = explainability_metrics(
        model=robust_model,
        dataset=test_eval_subset,
        device=DEVICE,
        n_samples=config.xai_metric_samples,
    )

    print("Saving Grad-CAM gallery...")
    gradcam_dir = config.output_dir / "gradcam"
    save_gradcam_gallery(
        model=robust_model,
        dataset=test_eval_subset,
        class_names=class_names,
        output_dir=gradcam_dir,
        device=DEVICE,
        mean=config.mean,
        std=config.std,
        n_samples=config.gradcam_samples,
    )

    print("Saving Baseline vs Proposed Grad-CAM comparisons...")
    comparison_dir = config.output_dir / "gradcam_comparison"
    save_gradcam_before_after(
        baseline_model=baseline_model,
        proposed_model=robust_model,
        dataset=test_eval_subset,
        class_names=class_names,
        output_dir=comparison_dir,
        device=DEVICE,
        mean=config.mean,
        std=config.std,
        n_samples=min(config.gradcam_samples, 30),
    )

    final_summary = {
        "config": {
            "seed": config.seed,
            "device": str(DEVICE),
            "batch_size": config.batch_size,
            "image_size": config.image_size,
            "baseline_epochs": config.baseline_epochs,
            "robust_epochs": config.robust_epochs,
            "learning_rate": config.learning_rate,
            "lambda_attention": config.lambda_attention,
            "split": "70/15/15",
        },
        "baseline": {
            "test_clean": baseline_clean,
            "test_shifted": baseline_shift,
            "xai": baseline_xai,
        },
        "robust": {
            "test_clean": robust_clean,
            "test_shifted": robust_shift,
            "xai": robust_xai,
        },
    }

    save_history_csv(baseline_history, config.output_dir / "baseline_history.csv")
    save_history_csv(robust_history, config.output_dir / "robust_history.csv")
    save_json(final_summary, config.output_dir / "final_results.json")

    print("\nFinal summary:")
    print(json.dumps(final_summary, indent=2))
    print(f"\nSaved artifacts in: {config.output_dir}")
    print("- baseline_history.csv")
    print("- robust_history.csv")
    print("- final_results.json")
    print("- gradcam/*.png")
    print("- gradcam_comparison/*.png")
