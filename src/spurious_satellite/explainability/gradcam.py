from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


def denormalize_image(image_tensor: torch.Tensor, mean: tuple, std: tuple) -> np.ndarray:
    image = image_tensor.detach().cpu().clone()
    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)
    image = image * std_tensor + mean_tensor
    image = image.clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    target_class: Optional[int] = None,
) -> np.ndarray:
    model.eval()
    input_image = image_tensor.unsqueeze(0).to(device)

    logits = model(input_image)
    if target_class is None:
        target_class = int(logits.argmax(dim=1).item())

    score = logits[0, target_class]
    gradients = torch.autograd.grad(score, model.features, retain_graph=False, create_graph=False)[0]

    features = model.features[0].detach()
    gradients = gradients[0].detach()
    weights = gradients.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * features).sum(dim=0, keepdim=True))

    cam = F.interpolate(
        cam.unsqueeze(0),
        size=(image_tensor.shape[1], image_tensor.shape[2]),
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy().astype(np.float32)


def save_gradcam_gallery(
    model: nn.Module,
    dataset: Dataset,
    class_names: List[str],
    output_dir: Path,
    device: torch.device,
    mean: tuple,
    std: tuple,
    n_samples: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    n_samples = min(n_samples, len(dataset))

    for index in range(n_samples):
        image_tensor, label = dataset[index]
        cam = generate_gradcam(model, image_tensor, device, target_class=label)
        rgb_image = denormalize_image(image_tensor, mean, std)

        figure, axes = plt.subplots(1, 3, figsize=(14, 5))

        axes[0].imshow(rgb_image)
        axes[0].set_title(f"Image | {class_names[label]}")
        axes[0].axis("off")

        axes[1].imshow(cam, cmap="jet")
        axes[1].set_title("Grad-CAM")
        axes[1].axis("off")

        axes[2].imshow(rgb_image)
        axes[2].imshow(cam, cmap="jet", alpha=0.45)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_dir / f"sample_{index:03d}.png", dpi=300)
        plt.close(figure)


def save_gradcam_before_after(
    baseline_model: nn.Module,
    proposed_model: nn.Module,
    dataset: Dataset,
    class_names: List[str],
    output_dir: Path,
    device: torch.device,
    mean: tuple,
    std: tuple,
    n_samples: int,
) -> None:
    """Save side-by-side Baseline vs Proposed Grad-CAM overlays for reviewer-friendly comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_samples = min(n_samples, len(dataset))

    for index in range(n_samples):
        image_tensor, label = dataset[index]
        baseline_cam = generate_gradcam(baseline_model, image_tensor, device, target_class=label)
        proposed_cam = generate_gradcam(proposed_model, image_tensor, device, target_class=label)
        rgb_image = denormalize_image(image_tensor, mean, std)

        figure, axes = plt.subplots(1, 3, figsize=(16, 5))

        axes[0].imshow(rgb_image)
        axes[0].set_title(f"Input | {class_names[label]}")
        axes[0].axis("off")

        axes[1].imshow(rgb_image)
        axes[1].imshow(baseline_cam, cmap="jet", alpha=0.45)
        axes[1].set_title("Baseline Grad-CAM")
        axes[1].axis("off")

        axes[2].imshow(rgb_image)
        axes[2].imshow(proposed_cam, cmap="jet", alpha=0.45)
        axes[2].set_title("Proposed Grad-CAM")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_dir / f"comparison_{index:03d}.png", dpi=300)
        plt.close(figure)
