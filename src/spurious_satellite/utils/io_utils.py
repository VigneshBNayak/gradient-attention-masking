import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(data: Dict, filename: Path) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def save_history_csv(history: List[Dict], filename: Path) -> None:
    if not history:
        return
    filename.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with filename.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
