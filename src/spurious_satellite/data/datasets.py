from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets


class CleanImageFolder(datasets.ImageFolder):
    def find_classes(self, directory: str):
        classes, class_to_idx = super().find_classes(directory)
        if "allBands" not in class_to_idx:
            return classes, class_to_idx

        filtered_classes = [name for name in classes if name != "allBands"]
        filtered_mapping = {name: idx for idx, name in enumerate(filtered_classes)}
        return filtered_classes, filtered_mapping


def is_valid_file(path: str, valid_extensions: tuple) -> bool:
    return path.lower().endswith(valid_extensions)


def choose_dataset_root(data_dir: Path) -> Path:
    nested_root = data_dir / "allBands"
    root_classes = [child for child in data_dir.iterdir() if child.is_dir() and child.name != "allBands"]

    if len(root_classes) >= 2:
        return data_dir

    if nested_root.exists() and nested_root.is_dir():
        nested_classes = [child for child in nested_root.iterdir() if child.is_dir()]
        if len(nested_classes) >= 2:
            return nested_root

    return data_dir


class IndexedTransformSubset(Dataset):
    def __init__(self, base_dataset: Dataset, indices: List[int], transform=None):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[self.indices[idx]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class ShiftedRobustnessSubset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        indices: List[int],
        transform,
        class_to_idx: Dict[str, int],
        forest_green_factor: float = 0.35,
        river_blue_factor: float = 0.35,
    ):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
        self.forest_idx = class_to_idx.get("Forest")
        self.river_idx = class_to_idx.get("River")
        self.forest_green_factor = forest_green_factor
        self.river_blue_factor = river_blue_factor

    @staticmethod
    def _scale_channel(image: Image.Image, channel: int, factor: float) -> Image.Image:
        array = np.asarray(image).astype(np.float32)
        array[..., channel] *= factor
        array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[self.indices[idx]]

        if self.forest_idx is not None and label == self.forest_idx:
            image = self._scale_channel(image, channel=1, factor=self.forest_green_factor)
        elif self.river_idx is not None and label == self.river_idx:
            image = self._scale_channel(image, channel=2, factor=self.river_blue_factor)

        image = self.transform(image)
        return image, label


def split_indices(n_samples: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.randperm(n_samples, generator=generator).tolist()

    train_count = int(0.70 * n_samples)
    val_count = int(0.15 * n_samples)
    test_count = n_samples - train_count - val_count

    train_idx = shuffled[:train_count]
    val_idx = shuffled[train_count : train_count + val_count]
    test_idx = shuffled[train_count + val_count : train_count + val_count + test_count]

    return train_idx, val_idx, test_idx


def make_loaders(
    base_dataset,
    train_indices,
    val_indices,
    test_indices,
    train_transform,
    eval_transform,
    class_to_idx,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
):
    train_set = IndexedTransformSubset(base_dataset, train_indices, transform=train_transform)
    val_set = IndexedTransformSubset(base_dataset, val_indices, transform=eval_transform)
    test_set = IndexedTransformSubset(base_dataset, test_indices, transform=eval_transform)
    shifted_test_set = ShiftedRobustnessSubset(
        base_dataset=base_dataset,
        indices=test_indices,
        transform=eval_transform,
        class_to_idx=class_to_idx,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    shifted_test_loader = DataLoader(
        shifted_test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, shifted_test_loader
