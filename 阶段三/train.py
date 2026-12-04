"""第三阶段：MLP 回归项目的完整训练脚本。

运行：
    python train.py
    python train.py --epochs 500 --plot

脚本会：
1. 生成 y=sin(x) 数据，并按固定种子切分 train/validation/test；
2. 用 Linear -> ReLU -> Linear -> ReLU -> Linear 训练 MSE；
3. 每个 epoch 记录训练损失和验证损失；
4. 保存包含模型结构超参数、权重和损失历史的 checkpoint；
5. 重新创建模型并 load_state_dict；
6. 对新数据做预测并打印结果；
7. 可选地保存损失曲线和预测曲线。

详细学习解释见：第三阶段_MLP回归_学习笔记.md
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import math
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MyModel


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_DIR / "sine_mlp_checkpoint.pt"
DEFAULT_HISTORY = PROJECT_DIR / "loss_history.json"


def set_seed(seed: int = 42) -> None:
    """固定随机性，方便复现实验；不保证所有 GPU 算子绝对确定。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_datasets(seed: int = 42) -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """生成并切分数据。

    这里先生成 600 个均匀采样点，再随机打乱索引：
    - train 70%：用于计算梯度并更新参数；
    - validation 15%：训练过程中监控泛化，不参与更新；
    - test 15%：训练结束后做一次最终检查。

    每个样本是一个输入输出对：(x_i, sin(x_i))，形状为 [1]。
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(-torch.pi, torch.pi, 600, dtype=torch.float32).reshape(-1, 1)
    y = torch.sin(x)
    permutation = torch.randperm(x.shape[0], generator=generator)

    n_train = int(0.70 * len(x))
    n_validation = int(0.15 * len(x))
    train_idx = permutation[:n_train]
    validation_idx = permutation[n_train:n_train + n_validation]
    test_idx = permutation[n_train + n_validation:]

    return (
        TensorDataset(x[train_idx], y[train_idx]),
        TensorDataset(x[validation_idx], y[validation_idx]),
        TensorDataset(x[test_idx], y[test_idx]),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """训练一个 epoch，返回按样本数加权的平均 MSE。"""
    model.train()  # 开启训练模式；本模型没有 Dropout/BatchNorm，但要养成规范。
    total_loss = 0.0
    total_examples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        # 1. forward：建立本批次计算图并得到预测。
        predictions = model(x_batch)
        loss = loss_function(predictions, y_batch)

        # 2. 清零：PyTorch 默认累加梯度，必须清除上一批梯度。
        optimizer.zero_grad()
        # 3. backward：根据 loss 对每个可训练参数求偏导，写入 .grad。
        loss.backward()
        # 4. step：Adam 读取梯度，更新 weight 和 bias。
        optimizer.step()

        batch_size = x_batch.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """在验证/测试集上计算平均损失，不构建梯度图。"""
    model.eval()  # 评估模式；若模型含 Dropout/BatchNorm，这一步会改变行为。
    total_loss = 0.0
    total_examples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        predictions = model(x_batch)
        loss = loss_function(predictions, y_batch)
        batch_size = x_batch.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def save_checkpoint(
    path: Path,
    model: MyModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict[str, list[float]],
    seed: int,
) -> None:
    """保存可复现加载所需信息；state_dict 是推荐的权重保存方式。"""
    checkpoint = {
        "epoch": epoch,
        "model_config": {"hidden_dim": model.fc1.out_features},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "seed": seed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[MyModel, dict[str, Any]]:
    """加载 checkpoint：先按同样结构创建模型，再加载参数。"""
    # 本 checkpoint 只包含张量和基础 Python 类型，可使用受限加载模式。
    # weights_only=True 也支持这种字典，不意味着文件只能有权重。
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["model_config"]
    model = MyModel(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_new_data(model: nn.Module, x_values: list[float], device: torch.device) -> torch.Tensor:
    """对未参与训练的新 x 预测；返回 CPU 上的一维张量。"""
    x_new = torch.tensor(x_values, dtype=torch.float32, device=device).reshape(-1, 1)
    model.eval()
    with torch.no_grad():
        predictions = model(x_new)
    return predictions.squeeze(1).cpu()


def write_history(path: Path, history: dict[str, list[float]]) -> None:
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def save_plots(history: dict[str, list[float]], model: nn.Module, device: torch.device, output_dir: Path) -> bool:
    """保存两张可视化图；matplotlib 缺失时给出安装提示而不中断训练结果。"""
    try:
        import matplotlib
        matplotlib.use("Agg")  # 只保存文件，不要求桌面绘图窗口。
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图；loss_history.json 仍然会保存。")
        return False

    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train MSE")
    plt.plot(epochs, history["validation_loss"], label="validation MSE")
    plt.xlabel("Epoch")
    plt.yscale("log")  # 对数坐标能看清接近零的误差及后期波动。
    plt.ylabel("MSE loss (log scale)")
    plt.title("Training and validation loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close()

    x_plot = torch.linspace(-torch.pi, torch.pi, 400).reshape(-1, 1).to(device)
    with torch.no_grad():
        y_plot = model(x_plot).cpu()
    plt.figure(figsize=(8, 5))
    plt.plot(x_plot.cpu(), torch.sin(x_plot.cpu()), label="true sin(x)")
    plt.plot(x_plot.cpu(), y_plot, label="MLP prediction")
    plt.scatter([-2.5, -0.5, 0.5, 2.5], predict_new_data(model, [-2.5, -0.5, 0.5, 2.5], device), label="new points")
    plt.xlabel("x (radians)")
    plt.ylabel("y")
    plt.title("MLP approximation of sin(x)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "new_data_predictions.png", dpi=150)
    plt.close()
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an MLP on y=sin(x).")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--predict-only", action="store_true", help="仅加载已有模型进行预测")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="预测模式加载的文件")
    parser.add_argument("--x", type=float, nargs="+", default=[-2.5, -0.5, 0.5, 2.5], help="预测模式的输入，单位为弧度")
    parser.add_argument("--plot", action="store_true", help="保存 matplotlib 曲线")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("epochs/batch-size must be positive and learning-rate must be > 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda, but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    # 微型网络使用单线程 CPU，避免大量线程调度开销。
    torch.set_num_threads(1)
    if args.predict_only:
        loaded_model, _ = load_checkpoint(args.checkpoint, device)
        values = predict_new_data(loaded_model, args.x, device).tolist()
        for x_value, prediction in zip(args.x, values):
            print(f"x={x_value:.6f}, prediction={prediction:.6f}, sin(x)={math.sin(x_value):.6f}")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    train_dataset, validation_dataset, test_dataset = make_datasets(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = MyModel(hidden_dim=args.hidden_dim).to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}

    print(f"device={device}; train={len(train_dataset)}, validation={len(validation_dataset)}, test={len(test_dataset)}")
    print(model)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_function, optimizer, device)
        validation_loss = evaluate(model, validation_loader, loss_function, device)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d}/{args.epochs} | train MSE {train_loss:.6f} | validation MSE {validation_loss:.6f}")

    checkpoint_path = args.output_dir / DEFAULT_CHECKPOINT.name
    history_path = args.output_dir / DEFAULT_HISTORY.name
    save_checkpoint(checkpoint_path, model, optimizer, args.epochs, history, args.seed)
    write_history(history_path, history)

    loaded_model, _ = load_checkpoint(checkpoint_path, device)
    # 同一输入在保存前后应得到相同输出，验证权重恢复是否完整。
    probe = torch.tensor([[-2.5], [0.0], [2.5]], device=device)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(probe), loaded_model(probe))
    print("Checkpoint reload prediction check: PASS")
    test_loss = evaluate(loaded_model, test_loader, loss_function, device)
    print(f"test MSE after loading checkpoint: {test_loss:.6f}")
    print(f"checkpoint saved to: {checkpoint_path}")
    print(f"loss history saved to: {history_path}")

    new_x = [-2.5, -0.5, 0.5, 2.5]
    predictions = predict_new_data(loaded_model, new_x, device)
    print("\nNew-data predictions (x, predicted sin(x), true sin(x), absolute error):")
    for x_value, prediction in zip(new_x, predictions.tolist()):
        truth = math.sin(x_value)
        print(f"  {x_value:5.2f} | {prediction: .6f} | {truth: .6f} | {abs(prediction - truth):.6f}")

    if args.plot and save_plots(history, loaded_model, device, args.output_dir):
        print(f"plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
