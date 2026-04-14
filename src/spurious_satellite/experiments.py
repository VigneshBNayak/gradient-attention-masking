import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Subset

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


def _build_dataset(config: ExperimentConfig):
    dataset_root = choose_dataset_root(config.data_dir)
    base_dataset = CleanImageFolder(
        root=str(dataset_root),
        transform=None,
        is_valid_file=lambda path: is_valid_file(path, config.valid_extensions),
    )
    return dataset_root, base_dataset


def _maybe_subsample_dataset(dataset, fraction: float, seed: int):
    if fraction >= 1.0:
        return dataset

    subset_size = max(1, int(len(dataset) * fraction))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()[:subset_size]
    return Subset(dataset, indices)


def _train_and_eval_variant(
    config: ExperimentConfig,
    seed: int,
    use_augmentation: bool,
    use_attention: bool,
    variant_name: str,
    save_artifacts: bool = False,
    base_dataset=None,
) -> Dict:
    set_seed(seed)
    if base_dataset is None:
        _, base_dataset = _build_dataset(config)

    class_names = base_dataset.classes
    class_to_idx = base_dataset.class_to_idx
    num_classes = len(class_names)

    train_indices, val_indices, test_indices = split_indices(len(base_dataset), seed=seed)
    train_baseline_tf, train_robust_tf, eval_tf = build_transforms(
        image_size=config.image_size,
        mean=config.mean,
        std=config.std,
    )
    train_transform = train_robust_tf if use_augmentation else train_baseline_tf

    train_loader, val_loader, test_loader, shifted_test_loader = make_loaders(
        base_dataset=base_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        train_transform=train_transform,
        eval_transform=eval_tf,
        class_to_idx=class_to_idx,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )

    model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)
    if config.freeze_backbone and not use_attention:
        for parameter in model.backbone.features.parameters():
            parameter.requires_grad = False
        for parameter in model.backbone.classifier.parameters():
            parameter.requires_grad = True

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        epochs=config.robust_epochs if (use_augmentation or use_attention) else config.baseline_epochs,
        learning_rate=config.learning_rate,
        device=DEVICE,
        lambda_attention=config.lambda_attention if use_attention else 0.0,
    )

    clean_metrics = evaluate_model(model, test_loader, num_classes, DEVICE)
    shifted_metrics = evaluate_model(model, shifted_test_loader, num_classes, DEVICE)

    result = {
        "variant": variant_name,
        "seed": seed,
        "use_augmentation": use_augmentation,
        "use_attention": use_attention,
        "clean": clean_metrics,
        "shifted": shifted_metrics,
    }

    model_dir = config.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{variant_name}_seed_{seed}.pth"
    torch.save(model.state_dict(), model_path)
    result["model_path"] = str(model_path)

    if save_artifacts:
        test_eval_subset = IndexedTransformSubset(base_dataset, test_indices, transform=eval_tf)
        xai_metrics = explainability_metrics(
            model=model,
            dataset=test_eval_subset,
            device=DEVICE,
            n_samples=config.xai_metric_samples,
        )
        gradcam_dir = config.output_dir / "gradcam" / variant_name
        save_gradcam_gallery(
            model=model,
            dataset=test_eval_subset,
            class_names=class_names,
            output_dir=gradcam_dir,
            device=DEVICE,
            mean=config.mean,
            std=config.std,
            n_samples=config.gradcam_samples,
        )
        result["xai"] = xai_metrics
        save_history_csv(history, config.output_dir / f"{variant_name}_seed_{seed}_history.csv")

    return result


def _aggregate_metrics(results: List[Dict]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    metric_paths = [
        ("clean", "accuracy"),
        ("clean", "precision_macro"),
        ("clean", "recall_macro"),
        ("clean", "f1_macro"),
        ("shifted", "accuracy"),
        ("shifted", "precision_macro"),
        ("shifted", "recall_macro"),
        ("shifted", "f1_macro"),
    ]

    for group_name, metric_name in metric_paths:
        values = [result[group_name][metric_name] for result in results]
        summary[f"{group_name}_{metric_name}_mean"] = float(np.mean(values))
        summary[f"{group_name}_{metric_name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    xai_entries = [result["xai"] for result in results if "xai" in result]
    if xai_entries:
        metric_names = xai_entries[0].keys()
        for metric_name in metric_names:
            values = [entry[metric_name] for entry in xai_entries if metric_name in entry]
            summary[f"xai_{metric_name}_mean"] = float(np.mean(values))
            summary[f"xai_{metric_name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    return summary


def _evaluate_saved_model(
    config: ExperimentConfig,
    base_dataset,
    seed: int,
    variant_name: str,
    use_augmentation: bool,
    use_attention: bool,
    model_path: Path,
) -> Dict:
    class_to_idx = base_dataset.class_to_idx
    num_classes = len(base_dataset.classes)

    train_indices, val_indices, test_indices = split_indices(len(base_dataset), seed=seed)
    train_baseline_tf, _, eval_tf = build_transforms(
        image_size=config.image_size,
        mean=config.mean,
        std=config.std,
    )

    _, _, test_loader, shifted_test_loader = make_loaders(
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

    model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    clean_metrics = evaluate_model(model, test_loader, num_classes, DEVICE)
    shifted_metrics = evaluate_model(model, shifted_test_loader, num_classes, DEVICE)

    return {
        "variant": variant_name,
        "seed": seed,
        "use_augmentation": use_augmentation,
        "use_attention": use_attention,
        "clean": clean_metrics,
        "shifted": shifted_metrics,
        "model_path": str(model_path),
    }


def _save_comparison_from_ablation_rows(
    config: ExperimentConfig,
    base_dataset,
    ablation_rows: List[Dict],
    seed: int,
) -> None:
    row_by_variant = {row["variant"]: row for row in ablation_rows}
    baseline_row = row_by_variant.get("baseline")
    full_row = row_by_variant.get("full_model")
    if not baseline_row or not full_row:
        return

    baseline_path = Path(baseline_row["model_path"])
    full_path = Path(full_row["model_path"])
    if not baseline_path.exists() or not full_path.exists():
        return

    num_classes = len(base_dataset.classes)
    baseline_model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)
    full_model = MobileNetV2WithHooks(num_classes=num_classes).to(DEVICE)

    baseline_model.load_state_dict(torch.load(baseline_path, map_location=DEVICE))
    full_model.load_state_dict(torch.load(full_path, map_location=DEVICE))

    _, _, test_indices = split_indices(len(base_dataset), seed=seed)
    _, _, eval_tf = build_transforms(
        image_size=config.image_size,
        mean=config.mean,
        std=config.std,
    )
    test_eval_subset = IndexedTransformSubset(base_dataset, test_indices, transform=eval_tf)

    comparison_dir = config.output_dir / "gradcam_comparison"
    save_gradcam_before_after(
        baseline_model=baseline_model,
        proposed_model=full_model,
        dataset=test_eval_subset,
        class_names=base_dataset.classes,
        output_dir=comparison_dir,
        device=DEVICE,
        mean=config.mean,
        std=config.std,
        n_samples=min(config.gradcam_samples, 30),
    )


def run_seeded_ablation_study(config: ExperimentConfig, seeds: List[int]) -> Dict:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        {"name": "baseline", "augmentation": False, "attention": False},
        {"name": "augmentation_only", "augmentation": True, "attention": False},
        {"name": "attention_only", "augmentation": False, "attention": True},
        {"name": "full_model", "augmentation": True, "attention": True},
    ]

    all_results: Dict[str, List[Dict]] = {variant["name"]: [] for variant in variants}

    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        for variant in variants:
            print(f"Running variant: {variant['name']}")
            save_artifacts = variant["name"] == "full_model" and seed == seeds[0]
            result = _train_and_eval_variant(
                config=config,
                seed=seed,
                use_augmentation=variant["augmentation"],
                use_attention=variant["attention"],
                variant_name=variant["name"],
                save_artifacts=save_artifacts,
            )
            all_results[variant["name"]].append(result)

    summary = {
        "config": {
            "seeds": seeds,
            "device": str(DEVICE),
            "batch_size": config.batch_size,
            "image_size": config.image_size,
            "baseline_epochs": config.baseline_epochs,
            "robust_epochs": config.robust_epochs,
            "learning_rate": config.learning_rate,
            "lambda_attention": config.lambda_attention,
            "split": "70/15/15",
        },
        "variants": {},
    }

    table_rows = []
    for variant_name, results in all_results.items():
        aggregated = _aggregate_metrics(results)
        summary["variants"][variant_name] = {
            "per_seed": results,
            "mean_std": aggregated,
        }
        table_rows.append(
            {
                "variant": variant_name,
                "clean_accuracy_mean": aggregated["clean_accuracy_mean"],
                "clean_accuracy_std": aggregated["clean_accuracy_std"],
                "clean_f1_mean": aggregated["clean_f1_macro_mean"],
                "clean_f1_std": aggregated["clean_f1_macro_std"],
                "shifted_accuracy_mean": aggregated["shifted_accuracy_mean"],
                "shifted_accuracy_std": aggregated["shifted_accuracy_std"],
                "shifted_f1_mean": aggregated["shifted_f1_macro_mean"],
                "shifted_f1_std": aggregated["shifted_f1_macro_std"],
            }
        )

    save_json(summary, config.output_dir / "ablation_summary.json")

    return {"summary": summary, "table_rows": table_rows}


def run_publication_study(
    config: ExperimentConfig,
    full_model_seeds: List[int],
    ablation_seed: int,
    skip_ablation: bool = False,
    resume: bool = True,
) -> Dict:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config = replace(config)
    _, full_dataset = _build_dataset(config)
    publication_dataset = _maybe_subsample_dataset(full_dataset, config.sample_fraction, ablation_seed)

    summary_path = config.output_dir / "publication_summary.json"
    prior_summary = {}
    if resume and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            prior_summary = json.load(handle)

    ablation_variants = [
        {"name": "baseline", "augmentation": False, "attention": False},
        {"name": "augmentation_only", "augmentation": True, "attention": False},
        {"name": "attention_only", "augmentation": False, "attention": True},
        {"name": "full_model", "augmentation": True, "attention": True},
    ]

    ablation_rows = prior_summary.get("ablation_table", [])
    if not skip_ablation and not ablation_rows:
        ablation_rows = []
        for variant in ablation_variants:
            variant_checkpoint = config.output_dir / "models" / f"{variant['name']}_seed_{ablation_seed}.pth"
            if resume and variant_checkpoint.exists():
                print(f"\n[Resume] Reusing ablation checkpoint for {variant['name']} seed {ablation_seed}: {variant_checkpoint}")
                result = _evaluate_saved_model(
                    config=config,
                    base_dataset=publication_dataset,
                    seed=ablation_seed,
                    variant_name=variant["name"],
                    use_augmentation=variant["augmentation"],
                    use_attention=variant["attention"],
                    model_path=variant_checkpoint,
                )
            else:
                print(f"\n[Ablation] Running {variant['name']} at seed {ablation_seed}")
                result = _train_and_eval_variant(
                    config=config,
                    seed=ablation_seed,
                    use_augmentation=variant["augmentation"],
                    use_attention=variant["attention"],
                    variant_name=variant["name"],
                    save_artifacts=(variant["name"] == "full_model"),
                    base_dataset=publication_dataset,
                )
            ablation_rows.append(
                {
                    "variant": variant["name"],
                    "clean_accuracy": result["clean"]["accuracy"],
                    "clean_f1": result["clean"]["f1_macro"],
                    "shifted_accuracy": result["shifted"]["accuracy"],
                    "shifted_f1": result["shifted"]["f1_macro"],
                    "model_path": result["model_path"],
                }
            )

    full_model_results = prior_summary.get("full_model", {}).get("per_seed", [])
    completed_seeds = {item["seed"] for item in full_model_results}
    for seed in full_model_seeds:
        if seed in completed_seeds:
            print(f"\n[Resume] Skipping completed full model seed {seed}")
            continue

        resume_model_path = config.output_dir / "models" / f"full_model_main_seed_{seed}.pth"
        if resume and resume_model_path.exists():
            print(f"\n[Resume] Reusing checkpoint for seed {seed}: {resume_model_path}")
            result = _evaluate_saved_model(
                config=config,
                base_dataset=publication_dataset,
                seed=seed,
                variant_name="full_model_main",
                use_augmentation=True,
                use_attention=True,
                model_path=resume_model_path,
            )
            full_model_results.append(result)
            completed_seeds.add(seed)
            continue

        print(f"\n[Main] Running full model seed {seed}")
        result = _train_and_eval_variant(
            config=config,
            seed=seed,
            use_augmentation=True,
            use_attention=True,
            variant_name="full_model_main",
            save_artifacts=(seed == full_model_seeds[0]),
            base_dataset=publication_dataset,
        )
        full_model_results.append(result)
        completed_seeds.add(seed)

    aggregated_full_model = _aggregate_metrics(full_model_results) if full_model_results else {}

    summary = {
        "config": {
            "ablation_seed": ablation_seed,
            "full_model_seeds": full_model_seeds,
            "device": str(DEVICE),
            "batch_size": config.batch_size,
            "image_size": config.image_size,
            "baseline_epochs": config.baseline_epochs,
            "robust_epochs": config.robust_epochs,
            "learning_rate": config.learning_rate,
            "lambda_attention": config.lambda_attention,
            "split": "70/15/15",
        },
        "ablation_table": ablation_rows,
        "full_model": {
            "per_seed": full_model_results,
            "mean_std": aggregated_full_model,
        },
    }

    if full_model_results:
        best_full_model = max(full_model_results, key=lambda item: item["shifted"]["f1_macro"])
        summary["full_model"]["best_by_shifted_f1"] = {
            "seed": best_full_model["seed"],
            "shifted_f1": best_full_model["shifted"]["f1_macro"],
            "model_path": best_full_model["model_path"],
        }

    _save_comparison_from_ablation_rows(
        config=config,
        base_dataset=publication_dataset,
        ablation_rows=ablation_rows,
        seed=ablation_seed,
    )

    save_json(summary, config.output_dir / "publication_summary.json")
    return {"summary": summary, "ablation_rows": ablation_rows}
