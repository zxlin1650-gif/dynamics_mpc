"""独立读取磁盘文件、校验指纹、重放标签、显示前几条原始和归一化样本。"""
import argparse
import json
from pathlib import Path

from data import (PROJECT_DIR, DataConfig, dataset_fingerprint, load_split,
                  summarize_split, validate_arrays)
from environment import Action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "datasets/default")
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "config.json").read_text(encoding="utf-8"))
    config = DataConfig(**manifest["generation"])
    for split in ("train", "test"):
        arrays = load_split(args.data_dir / f"{split}.npz")
        if len(arrays["states"]) != getattr(config, f"{split}_samples"):
            raise ValueError("saved sample count differs from config")
        validate_arrays(arrays, config)
        if dataset_fingerprint(arrays) != manifest["array_fingerprints"][split]:
            raise ValueError("fingerprint mismatch")
        print(f"\n[{split}] shape={arrays['inputs'].shape} -> {arrays['targets'].shape}")
        print(json.dumps(summarize_split(arrays, config), indent=2))
        for i in range(min(5, len(arrays["states"]))):
            name = Action(int(arrays["actions"][i, 0])).name
            print("raw:", arrays["states"][i].tolist(), name,
                  "->", arrays["next_states"][i].tolist())
            print("net:", arrays["inputs"][i].tolist(), "->", arrays["targets"][i].tolist())
    print("\nPASS: all labels, shapes, dtypes, episodes and fingerprints checked.")


if __name__ == "__main__":
    main()
