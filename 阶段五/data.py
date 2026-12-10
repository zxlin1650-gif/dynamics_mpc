"""随机策略采集 transition，保存 NPZ、CSV、配置和数据统计。

运行：python data.py
此脚本只依赖 NumPy；PyTorch 的 Dataset 在 dataset.py 中。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from environment import Action, GridWorld


PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DataConfig:
    width: int = 7
    height: int = 7
    train_samples: int = 6000
    test_samples: int = 1200
    seed: int = 42
    episode_length: int = 50
    sampling: str = "random_walk"

    def validate(self):
        GridWorld(self.width, self.height)
        for name in ("train_samples", "test_samples", "episode_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.sampling not in ("random_walk", "independent"):
            raise ValueError("sampling must be random_walk or independent")


def normalize_positions(positions, width, height):
    """支持 [2] 和 [N, 2]；归一化常数来自已知网格，不从测试集拟合。"""
    GridWorld(width, height)  # 防止除以零。
    array = np.asarray(positions, dtype=np.float32)
    if array.ndim not in (1, 2) or array.shape[-1] != 2:
        raise ValueError("positions must have shape [2] or [N, 2]")
    scale = np.array([width - 1, height - 1], dtype=np.float32)
    return array / scale


def denormalize_positions(positions, width, height):
    """返回连续坐标；模型预测不应在计算连续误差前被取整。"""
    GridWorld(width, height)
    array = np.asarray(positions, dtype=np.float32)
    if array.ndim not in (1, 2) or array.shape[-1] != 2:
        raise ValueError("positions must have shape [2] or [N, 2]")
    return array * np.array([width - 1, height - 1], dtype=np.float32)


def make_features(states, actions, next_states, width, height):
    """输入 [N, 3]，目标 [N, 2]；第三列保留 action_id，不除以 4。"""
    normalized_states = normalize_positions(states, width, height)
    action_column = np.asarray(actions, dtype=np.float32).reshape(-1, 1)
    inputs = np.concatenate([normalized_states, action_column], axis=1)
    targets = normalize_positions(next_states, width, height)
    return inputs.astype(np.float32), targets.astype(np.float32)


def collect_transitions(config: DataConfig, n_samples: int, seed: int):
    """先保存旧状态，再执行动作，最后把旧状态、动作、新状态存成一行。

random_walk：每个 episode 随机起点，此后沿轨迹前进。
independent：每条样本都重新随机起点，等于长度为 1 的 episode。
"""
    config.validate()
    if not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    rng = np.random.default_rng(seed)  # 局部 RNG，不改变其他代码的全局随机状态。
    env = GridWorld(config.width, config.height)
    states = np.empty((n_samples, 2), dtype=np.int64)
    actions = np.empty((n_samples, 1), dtype=np.int64)
    next_states = np.empty((n_samples, 2), dtype=np.int64)
    episode_ids = np.empty(n_samples, dtype=np.int64)
    step_ids = np.empty(n_samples, dtype=np.int64)
    length = config.episode_length if config.sampling == "random_walk" else 1

    for i in range(n_samples):
        step_id = i % length
        if step_id == 0:
            env.reset((int(rng.integers(config.width)), int(rng.integers(config.height))))
        state = env.position                    # 动作之前！tuple 不会被下一步原地修改。
        action = int(rng.integers(len(Action)))  # 0、1、2、3、4 等概率选择。
        next_state = env.step(action)           # 标签来自真实环境。
        states[i] = state
        actions[i, 0] = action
        next_states[i] = next_state
        episode_ids[i] = i // length
        step_ids[i] = step_id

    inputs, targets = make_features(states, actions, next_states, config.width, config.height)
    return {
        "states": states, "actions": actions, "next_states": next_states,
        "inputs": inputs, "targets": targets,
        "episode_ids": episode_ids, "step_ids": step_ids,
    }


def validate_arrays(arrays, config: DataConfig):
    """逐行重放真实转移，检查标签配对、归一化、形状和轨迹连续性。"""
    config.validate()
    n = len(arrays["states"])
    if n == 0:
        raise ValueError("empty dataset")
    shapes = {"states": (n, 2), "actions": (n, 1), "next_states": (n, 2),
              "inputs": (n, 3), "targets": (n, 2),
              "episode_ids": (n,), "step_ids": (n,)}
    for name, shape in shapes.items():
        value = arrays[name]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid shape or nonfinite values: {name}")
        expected_dtype = np.float32 if name in ("inputs", "targets") else np.int64
        if value.dtype != expected_dtype:
            raise ValueError(f"wrong dtype: {name}")
    env = GridWorld(config.width, config.height)
    for state, action, target in zip(arrays["states"], arrays["actions"], arrays["next_states"]):
        expected = env.transition(state, int(action[0]))
        if not np.array_equal(target, expected):
            raise ValueError("label does not match the environment transition")
    inputs, targets = make_features(arrays["states"], arrays["actions"],
                                   arrays["next_states"], config.width, config.height)
    if not np.array_equal(arrays["inputs"], inputs) or not np.array_equal(arrays["targets"], targets):
        raise ValueError("normalized inputs or targets do not match raw data")
    length = config.episode_length if config.sampling == "random_walk" else 1
    index = np.arange(n)
    if not np.array_equal(arrays["episode_ids"], index // length):
        raise ValueError("invalid episode IDs")
    if not np.array_equal(arrays["step_ids"], index % length):
        raise ValueError("invalid step IDs")
    within_episode = arrays["step_ids"][1:] != 0
    if not np.array_equal(arrays["states"][1:][within_episode],
                          arrays["next_states"][:-1][within_episode]):
        raise ValueError("broken continuity within an episode")


def state_action_keys(arrays):
    return {(*map(int, state), int(action[0]))
            for state, action in zip(arrays["states"], arrays["actions"])}


def summarize_split(arrays, config):
    states, actions, next_states = arrays["states"], arrays["actions"][:, 0], arrays["next_states"]
    no_move = np.all(states == next_states, axis=1)
    at_edge = ((states[:, 0] == 0) | (states[:, 0] == config.width - 1)
               | (states[:, 1] == 0) | (states[:, 1] == config.height - 1))
    possible = config.width * config.height * len(Action)
    keys = state_action_keys(arrays)
    return {
        "samples": len(states),
        "episodes": int(arrays["episode_ids"][-1]) + 1,
        "action_counts": {a.name: int(np.sum(actions == a.value)) for a in Action},
        "edge_state_samples": int(at_edge.sum()),
        "no_move_samples": int(no_move.sum()),
        "blocked_move_samples": int(np.sum(no_move & (actions != Action.STAY))),
        "unique_states": len({tuple(state) for state in states.tolist()}),
        "unique_state_action_pairs": len(keys),
        "possible_state_action_pairs": possible,
        "state_action_coverage": len(keys) / possible,
    }


def dataset_fingerprint(arrays):
    """比较逻辑数组内容，不依赖 ZIP 文件头或压缩文件的时间戳。"""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = arrays[key]
        digest.update(f"{key}|{value.dtype}|{value.shape}".encode())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def load_split(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def write_csv(path, arrays):
    columns = ["episode_id", "step_id", "x", "y", "action_id", "action_name",
               "next_x", "next_y", "x_norm", "y_norm", "next_x_norm", "next_y_norm"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i in range(len(arrays["states"])):
            action = int(arrays["actions"][i, 0])
            writer.writerow([
                int(arrays["episode_ids"][i]), int(arrays["step_ids"][i]),
                *arrays["states"][i].tolist(), action, Action(action).name,
                *arrays["next_states"][i].tolist(),
                *arrays["inputs"][i, :2].tolist(), *arrays["targets"][i].tolist(),
            ])


def generate_and_save(config: DataConfig, output: Path):
    config.validate()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new --output: {output}")
    # 两个独立流：训练样本数变化不会改变测试集。
    train = collect_transitions(config, config.train_samples, config.seed)
    test = collect_transitions(config, config.test_samples, config.seed + 1)
    for arrays in (train, test):
        validate_arrays(arrays, config)
    train_keys, test_keys = state_action_keys(train), state_action_keys(test)
    summary = {"train": summarize_split(train, config), "test": summarize_split(test, config),
               "overlap": {
                   "shared_state_action_pairs": len(train_keys & test_keys),
                   "test_pairs_absent_from_train": len(test_keys - train_keys),
                   "meaning": "Separate trajectories; state-action values can repeat across splits.",
               }}
    manifest = {
        "schema_version": 1,
        "generation": asdict(config),
        "split_seeds": {"train": config.seed, "test": config.seed + 1},
        "policy": "uniform random action, probability 0.2 each",
        "reset": "uniform random x and y at each episode start; no goal termination",
        "coordinates": "origin at bottom-left; UP adds 1 to y; boundary clipping",
        "action_encoding": {a.name: a.value for a in Action},
        "input_columns": ["x / (width - 1)", "y / (height - 1)", "action_id"],
        "target_columns": ["next_x / (width - 1)", "next_y / (height - 1)"],
        "episode_identity": "(split_name, episode_id); IDs restart within each split",
        "array_fingerprints": {"train": dataset_fingerprint(train), "test": dataset_fingerprint(test)},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "source_sha256": {
            name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest()
            for name in ("environment.py", "data.py")
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, arrays in (("train", train), ("test", test)):
        np.savez_compressed(output / f"{name}.npz", **arrays)
        write_csv(output / f"{name}.csv", arrays)
    for name, content in (("config.json", manifest), ("summary.json", summary)):
        (output / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--height", type=int, default=7)
    parser.add_argument("--train-samples", type=int, default=6000)
    parser.add_argument("--test-samples", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episode-length", type=int, default=50)
    parser.add_argument("--sampling", choices=["random_walk", "independent"], default="random_walk")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "datasets" / "default")
    args = parser.parse_args()
    config = DataConfig(**{name: getattr(args, name) for name in DataConfig.__dataclass_fields__})
    summary = generate_and_save(config, args.output)
    print(json.dumps(summary, indent=2))
    print("Saved to:", args.output.resolve())


if __name__ == "__main__":
    main()
