from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, num_classes: int, device: torch.device) -> Dict[str, float]:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        for truth, pred in zip(labels.view(-1), predictions.view(-1)):
            confusion[truth.long(), pred.long()] += 1

    true_positive = confusion.diag()
    false_positive = confusion.sum(dim=0) - true_positive
    false_negative = confusion.sum(dim=1) - true_positive

    precision = true_positive / (true_positive + false_positive + 1e-12)
    recall = true_positive / (true_positive + false_negative + 1e-12)
    f1_score = 2 * precision * recall / (precision + recall + 1e-12)

    accuracy = float(true_positive.sum() / confusion.sum()) if confusion.sum() > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1_score.mean()),
    }
