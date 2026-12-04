"""阶段四：人工状态转移数据与自定义 Dataset。

直接运行：python dataset.py
单样本：[x, y, action] -> [next_x, next_y]，形状 [3] -> [2]。
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TransitionDataset(Dataset):
    """一个支持按整数索引读取的 map-style Dataset。

    inputs:  [N, 3]，每一行是 [x, y, action]。
    targets: [N, 2]，每一行是 [next_x, next_y]。

    这里只读取样本，不打乱、不拼 batch，也不训练模型。
    本阶段直接把小型数据放在 CPU 内存中；大数据可在 __getitem__ 中按需读取。
    """

    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        super().__init__()
        # 转成 float32，避免整数张量或 float64 与默认 float32 模型不匹配。
        inputs = torch.as_tensor(inputs, dtype=torch.float32)
        targets = torch.as_tensor(targets, dtype=torch.float32)
        if inputs.ndim != 2 or inputs.shape[1] != 3:
            raise ValueError(f"inputs 应为 [N, 3]，实际为 {tuple(inputs.shape)}")
        if targets.ndim != 2 or targets.shape[1] != 2:
            raise ValueError(f"targets 应为 [N, 2]，实际为 {tuple(targets.shape)}")
        if len(inputs) != len(targets):
            raise ValueError("inputs 和 targets 的样本数量必须一致")
        if len(inputs) == 0:
            raise ValueError("本示例不接受空数据集")
        if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
            raise ValueError("数据不能包含 NaN 或无穷值")
        # 数据不是模型参数，不需要梯度；clone 避免外部修改原张量影响数据集。
        self.inputs = inputs.detach().clone().contiguous()
        self.targets = targets.detach().clone().contiguous()

    def __len__(self) -> int:
        """len(dataset)：样本数量，不是特征数量或 batch 数量。"""
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """dataset[i]：返回第 i 个输入和对应目标，保持二者配对。"""
        return self.inputs[index], self.targets[index]


def make_transition_data(
    n_samples: int = 1024, seed: int = 42, noise_std: float = 0.03
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成独立采样的单步 transition，而不是同一条连续轨迹。

    x、y 均在 [-2, 2] 均匀采样，action 在 [-1, 1] 连续采样。
    action 是连续标量，不是离散类别编号。

    环境规律：
        next_x =  0.8*x + 0.2*y + 0.5*action + noise_x
        next_y = -0.1*x + 0.9*y - 0.3*action + noise_y

    标签噪声均值为 0，标准差 noise_std。模型不会调用这段生成函数预测，
    而是从 input/target 配对样本中学习规律。
    """
    if n_samples < 1:
        raise ValueError("n_samples 必须为正整数")
    if not 0.0 <= noise_std < float("inf"):
        raise ValueError("noise_std 必须为有限非负数")
    generator = torch.Generator().manual_seed(seed)
    states = 4.0 * torch.rand(n_samples, 2, generator=generator) - 2.0
    actions = 2.0 * torch.rand(n_samples, 1, generator=generator) - 1.0
    inputs = torch.cat([states, actions], dim=1)  # [N, 2] + [N, 1] -> [N, 3]

    x = inputs[:, 0:1]       # [N, 1]，保留列维度
    y = inputs[:, 1:2]       # [N, 1]
    action = inputs[:, 2:3]  # [N, 1]
    next_x = 0.8 * x + 0.2 * y + 0.5 * action
    next_y = -0.1 * x + 0.9 * y - 0.3 * action
    targets = torch.cat([next_x, next_y], dim=1)  # [N, 2]
    targets += noise_std * torch.randn(n_samples, 2, generator=generator)
    return inputs, targets


def main() -> None:
    inputs, targets = make_transition_data(n_samples=10, noise_std=0.0)
    dataset = TransitionDataset(inputs, targets)
    print("Number of samples:", len(dataset))
    print("All input / target shapes:", inputs.shape, targets.shape)
    one_input, one_target = dataset[0]
    print("One sample shapes:", one_input.shape, one_target.shape)
    print("One input [x, y, action]:", one_input.tolist())
    print("One target [next_x, next_y]:", one_target.tolist())
    print("dtype:", one_input.dtype, one_target.dtype)
    # 刻意检查无噪声样本的配对，防止输入与标签错位。
    x, y, action = one_input
    expected = torch.stack([0.8*x + 0.2*y + 0.5*action,
                            -0.1*x + 0.9*y - 0.3*action])
    torch.testing.assert_close(one_target, expected)
    print("Input/target pairing check: PASS")


if __name__ == "__main__":
    main()

