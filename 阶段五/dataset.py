"""阶段四到阶段五的连接：把保存的真实 transition 包装成 Dataset。"""
import torch
from torch.utils.data import Dataset

from data import load_split


class TransitionDataset(Dataset):
    def __init__(self, path):
        arrays = load_split(path)
        inputs, targets = arrays["inputs"], arrays["targets"]
        if inputs.ndim != 2 or inputs.shape[1] != 3:
            raise ValueError("inputs must have shape [N, 3]")
        if targets.shape != (len(inputs), 2) or len(inputs) == 0:
            raise ValueError("targets must have shape [N, 2], N > 0")
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        if not torch.isfinite(self.inputs).all() or not torch.isfinite(self.targets).all():
            raise ValueError("dataset contains NaN or Inf")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]
