from typing import Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from spurious_satellite.evaluation.classification import evaluate_model
from spurious_satellite.models.mobilenet_v2 import compute_attention_loss


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    lambda_attention: float = 0.0,
) -> List[Dict[str, float]]:
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            classification_loss = criterion(logits, labels)

            if lambda_attention > 0.0:
                gradients = torch.autograd.grad(
                    outputs=classification_loss,
                    inputs=model.features,
                    retain_graph=True,
                    create_graph=False,
                    allow_unused=False,
                )[0]
                attention_loss = compute_attention_loss(model.features, gradients)
                total_loss = classification_loss + (lambda_attention * attention_loss)
            else:
                total_loss = classification_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate_model(model, val_loader, num_classes, device)
        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        history.append(epoch_row)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1_macro']:.4f}"
        )

    return history
