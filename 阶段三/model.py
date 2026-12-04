"""第三阶段：用 MLP 学习 y = sin(x)。

本文件只定义模型，不负责训练。与 train.py 放在同一个目录。
直接运行：python model.py（检查网络结构和输入/输出形状）。
详细原理、实验步骤和通关答案见同目录的《第三阶段_MLP回归_学习笔记.md》。

形状约定：
    输入 x: [batch_size, 1]，每个样本是一个弧度值。
    输出 y: [batch_size, 1]，每个样本预测一个实数。
    隐藏层: [batch_size, hidden_dim]。

这里没有把 sin 写进 forward；网络必须从数据中学习近似关系。
"""

import torch
from torch import nn


class MyModel(nn.Module):
    """具有两个隐藏层的多层感知机（Multi-Layer Perceptron）。

    nn.Module 是 PyTorch 模型的基类，提供参数管理、设备迁移、
    train/eval 模式切换、state_dict 等机制。

    hidden_dim 表示每个隐藏层的宽度，不是输入样本数。
    默认网络：1 -> 64 -> 64 -> 1。
    """

    def __init__(self, hidden_dim: int = 64):
        # 首先初始化父类，让 PyTorch 建立子模块和参数的注册机制。
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")

        # 把层定义为 self 的属性，PyTorch 才能自动找到它们的参数。
        # 不要在 forward 中临时创建 Linear，否则会反复初始化新参数。
        self.fc1 = nn.Linear(in_features=1, out_features=hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(in_features=hidden_dim, out_features=hidden_dim)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(in_features=hidden_dim, out_features=1)

        # Linear 计算 x @ weight.T + bias。
        # fc1.weight: [hidden_dim, 1]；fc1.bias: [hidden_dim]。
        # ReLU 计算 max(0, x)，不改变形状，也没有可训练参数。
        # 输出层后不加 ReLU：sin(x) 有负数，输出必须允许为负。

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """定义一次前向计算；正常使用 model(x)，而不是 model.forward(x)。

        输入需是与模型同设备的 float32 张量，形状为 [B, 1]。
        torch.tensor([0.1, 0.2]) 是 [2]，需要 reshape(-1, 1)。
        本示例主动检查维度，尽早暴露初学者常见的形状错误。
        """
        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError(f"Expected x shape [B, 1], got {tuple(x.shape)}")

        # 假设 B=32、hidden_dim=64：
        x = self.fc1(x)       # [32, 1]  -> [32, 64]
        x = self.relu1(x)     # [32, 64] -> [32, 64]
        x = self.fc2(x)       # [32, 64] -> [32, 64]
        x = self.relu2(x)     # [32, 64] -> [32, 64]
        y_pred = self.fc3(x)  # [32, 64] -> [32, 1]
        return y_pred


def demonstrate_shapes() -> None:
    """可独立运行的小检查；此时模型还没训练，输出没有预测意义。"""
    torch.manual_seed(42)
    model = MyModel(hidden_dim=64)
    x = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        y_pred = model(x)
    print(model)
    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(y_pred.shape))
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
    print("Predictions BEFORE training:\n", y_pred)
    print("Targets:\n", torch.sin(x))
    # 默认参数量：(1*64+64) + (64*64+64) + (64*1+1) = 4353。
    assert y_pred.shape == x.shape


# 导入 from model import MyModel 时不会执行演示。
if __name__ == "__main__":
    demonstrate_shapes()
