"""阶段二通关示例：使用 DataLoader 写出最小批次训练循环。

运行：python train_with_dataloader.py
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autograd_demo import create_training_data


def train_one_epoch(model, dataloader, loss_function, optimizer):
    """训练一轮，返回按样本数加权的批次损失均值。"""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for inputs, targets in dataloader:
        predictions = model(inputs)
        loss = loss_function(predictions, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = inputs.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    torch.manual_seed(42)
    inputs, targets = create_training_data()
    dataset = TensorDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=20, shuffle=True)

    model = nn.Linear(1, 1)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with torch.no_grad():
        initial_loss = loss_function(model(inputs), targets).item()
    print(f"初始全体样本 MSE：{initial_loss:.8f}")

    for epoch in range(1, 101):
        average_loss = train_one_epoch(model, dataloader, loss_function, optimizer)
        if epoch == 1 or epoch % 20 == 0:
            print(f"epoch={epoch:3d} | 本轮批次平均 loss={average_loss:.8f} | "
                  f"w={model.weight.item():.6f} | b={model.bias.item():.6f}")

    model.eval()
    with torch.no_grad():
        final_loss = loss_function(model(inputs), targets).item()
        test_inputs = torch.tensor([[-2.0], [0.0], [3.0]])
        test_predictions = model(test_inputs)
    print(f"最终全体样本 MSE：{final_loss:.8f}")
    print("测试 x:", test_inputs.flatten().tolist())
    print("预测 y:", test_predictions.flatten().tolist())
    print("期望 y: [-3.0, 1.0, 7.0]")


if __name__ == "__main__":
    main()
