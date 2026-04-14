import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MobileNetV2WithHooks(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone.classifier[1] = nn.Linear(self.backbone.last_channel, num_classes)
        self.features = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features(x)
        self.features = features
        pooled = F.adaptive_avg_pool2d(features, (1, 1))
        logits = self.backbone.classifier(torch.flatten(pooled, 1))
        return logits


def compute_attention_loss(features: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    attention_map = torch.relu((weights * features).sum(dim=1, keepdim=True))
    attention_map = attention_map / (attention_map.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return attention_map.mean()
