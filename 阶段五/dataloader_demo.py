"""查看单样本、一个 batch 和完整一轮；不训练网络。"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import PROJECT_DIR
from dataset import TransitionDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "datasets/default")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    train = TransitionDataset(args.data_dir / "train.npz")
    test = TransitionDataset(args.data_dir / "test.npz")
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(2026))
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=0)
    one_input, one_target = train[0]
    print("Samples: train =", len(train), "; test =", len(test))
    print("One input:", one_input, "shape:", tuple(one_input.shape))
    print("One target:", one_target, "shape:", tuple(one_target.shape))
    print("dtype:", one_input.dtype, one_target.dtype, "; requires_grad:", one_input.requires_grad)
    batch_inputs, batch_targets = next(iter(loader))
    print("Batch shapes:", tuple(batch_inputs.shape), tuple(batch_targets.shape))
    count = sum(len(inputs) for inputs, targets in loader)
    print("One full train epoch:", len(loader), "batches,", count, "samples")
    print("Test batches:", len(test_loader))
    assert count == len(train)


if __name__ == "__main__":
    main()
