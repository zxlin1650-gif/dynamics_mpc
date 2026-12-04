"""阶段二：分别用手动梯度更新和 nn/optim 学习 y = 2x + 1。

运行：python autograd_demo.py
依赖：python -m pip install torch
"""

import torch
from torch import nn


LEARNING_RATE = 0.1
EPOCHS = 300


def create_training_data():
    """构造 100 个无噪声样本，形状均为 [样本数, 特征数]。"""
    inputs = torch.linspace(-1.0, 1.0, 100).reshape(-1, 1)
    targets = 2.0 * inputs + 1.0
    return inputs, targets


def train_manually(inputs, targets):
    """直接创建叶子张量，并通过参数的 .grad 手动更新。"""
    weight = torch.tensor(0.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    history = []

    print("\n=== 1. 手动更新参数 ===")
    for epoch in range(EPOCHS):
        # forward：根据当前参数计算预测值。
        predictions = weight * inputs + bias
        # loss：对所有样本的平方误差取平均，得到一个标量。
        loss = ((predictions - targets) ** 2).mean()

        # zero_grad：清除上一轮梯度；第一次迭代时 .grad 为 None。
        if weight.grad is not None:
            weight.grad.zero_()
        if bias.grad is not None:
            bias.grad.zero_()

        # backward：把梯度写入 weight.grad 和 bias.grad。
        loss.backward()
        if epoch == 0:
            print(f"首轮梯度：dw={weight.grad.item():.6f}, "
                  f"db={bias.grad.item():.6f}")

        # 更新参数时不记录计算图，并保留原来的可训练叶子张量。
        with torch.no_grad():
            weight -= LEARNING_RATE * weight.grad
            bias -= LEARNING_RATE * bias.grad

        history.append(loss.item())
        if epoch == 0 or (epoch + 1) % 50 == 0:
            # loss 是本次更新前的损失，w、b 是本次更新后的参数。
            print(f"epoch={epoch + 1:3d} | loss={loss.item():.8f} | "
                  f"w={weight.item():.6f} | b={bias.item():.6f}")

    with torch.no_grad():
        final_loss = ((weight * inputs + bias - targets) ** 2).mean().item()
        test_inputs = torch.tensor([[-2.0], [0.0], [3.0]])
        test_predictions = weight * test_inputs + bias
    print(f"训练完成：初始损失={history[0]:.8f}，最终损失={final_loss:.8f}")
    print("测试 x:", test_inputs.flatten().tolist())
    print("预测 y:", test_predictions.flatten().tolist())
    print("期望 y: [-3.0, 1.0, 7.0]")
    return weight.detach(), bias.detach(), history


def train_with_nn_and_optim(inputs, targets):
    """使用 Linear、MSELoss 和 SGD 完成同样的任务。"""
    torch.manual_seed(42)
    model = nn.Linear(in_features=1, out_features=1)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    history = []

    print("\n=== 2. 使用 torch.nn 和 torch.optim ===")
    model.train()
    for epoch in range(EPOCHS):
        predictions = model(inputs)                 # forward
        loss = loss_function(predictions, targets)   # loss
        optimizer.zero_grad()                       # zero_grad
        loss.backward()                             # backward
        optimizer.step()                            # 更新参数

        history.append(loss.item())
        if epoch == 0 or (epoch + 1) % 50 == 0:
            print(f"epoch={epoch + 1:3d} | loss={loss.item():.8f} | "
                  f"w={model.weight.item():.6f} | b={model.bias.item():.6f}")

    model.eval()
    with torch.no_grad():
        final_loss = loss_function(model(inputs), targets).item()
        test_inputs = torch.tensor([[-2.0], [0.0], [3.0]])
        test_predictions = model(test_inputs)
    print(f"训练完成：初始损失={history[0]:.8f}，最终损失={final_loss:.8f}")
    print("测试 x:", test_inputs.flatten().tolist())
    print("预测 y:", test_predictions.flatten().tolist())
    print("期望 y: [-3.0, 1.0, 7.0]")
    return model, history


def main():
    inputs, targets = create_training_data()
    print("训练数据形状：", tuple(inputs.shape), tuple(targets.shape))
    print(f"目标：学习 y = 2x + 1；学习率={LEARNING_RATE}；轮数={EPOCHS}")
    train_manually(inputs, targets)
    train_with_nn_and_optim(inputs, targets)


if __name__ == "__main__":
    main()
