from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from spurious_satellite.explainability.gradcam import generate_gradcam


def explainability_metrics(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    n_samples: int = 50,
    topk_ratio: float = 0.2,
    noise_sigma: float = 0.03,
) -> Dict[str, float]:
    model.eval()
    n_samples = min(n_samples, len(dataset))

    faithfulness_scores = []
    sensitivity_scores = []

    for index in range(n_samples):
        image_tensor, _ = dataset[index]
        image = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image)
            predicted_class = int(logits.argmax(dim=1).item())
            original_score = float(logits[0, predicted_class].item())

        cam = generate_gradcam(model, image_tensor, device, target_class=predicted_class)

        threshold = np.quantile(cam, 1.0 - topk_ratio)
        keep_mask = cam < threshold
        keep_mask = torch.from_numpy(keep_mask.astype(np.float32)).to(device)

        occluded = image * keep_mask.unsqueeze(0)

        with torch.no_grad():
            occluded_logits = model(occluded)
            occluded_score = float(occluded_logits[0, predicted_class].item())

        faithfulness_scores.append(original_score - occluded_score)

        noisy_image = torch.clamp(image + (torch.randn_like(image) * noise_sigma), min=-3.0, max=3.0)
        noisy_cam = generate_gradcam(
            model,
            noisy_image.squeeze(0).detach().cpu(),
            device,
            target_class=predicted_class,
        )
        sensitivity_scores.append(float(np.mean(np.abs(cam - noisy_cam))))

    return {
        "faithfulness_mean_drop": float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0,
        "sensitivity_mean_abs_diff": float(np.mean(sensitivity_scores)) if sensitivity_scores else 0.0,
    }
