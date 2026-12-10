"""阶段四：用 Dataset + DataLoader 完成独立的训练与测试。

运行：
    python train.py
    python train.py --batch-size 8 --epochs 80
    python train.py --no-shuffle
    python train.py --batch-size 819 --epochs 400

默认 CPU；不需要 NumPy、matplotlib 或 GPU。
测试集只在训练完成后用于一次最终评估，不参与参数更新或模型选择。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset import TransitionDataset, make_transition_data


def train_one_epoch(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    """训练一轮。默认每个 batch 执行一次参数更新。"""
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch_inputs, batch_targets in loader:
        optimizer.zero_grad()              # 清除上一批梯度
        predictions = model(batch_inputs)  # [B, 3] -> [B, 2]
        loss = loss_fn(predictions, batch_targets)  # 一个标量
        loss.backward()                    # 计算梯度
        optimizer.step()                   # 更新参数：只发生在训练函数中

        actual_batch_size = len(batch_inputs)  # 最后一批可能较小
        total_loss += loss.item() * actual_batch_size
        total_samples += actual_batch_size
    # 每条样本都有两个输出；MSELoss 已对 B*2 个元素平均。
    # 因为每条样本的输出维度都相同，所以再按 B 加权能得到整轮逐元素 MSE。
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> float:
    """固定模型计算平均 MSE，不建立反向图，不调用优化器。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch_inputs, batch_targets in loader:
        predictions = model(batch_inputs)
        loss = loss_fn(predictions, batch_targets)
        actual_batch_size = len(batch_inputs)
        total_loss += loss.item() * actual_batch_size
        total_samples += actual_batch_size
    return total_loss / total_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--noise-std", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true",
                        help="关闭训练集打乱，用于学习比较")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "runs" / "default")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.samples < 2 or args.batch_size < 1 or args.test_batch_size < 1 or args.epochs < 1:
        raise ValueError("samples 至少为 2，batch-size、test-batch-size、epochs 必须为正数")
    if not 0.0 < args.test_ratio < 1.0:
        raise ValueError("test-ratio 必须在 0 和 1 之间")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("lr 必须为有限正数")
    if not math.isfinite(args.noise_std) or args.noise_std < 0:
        raise ValueError("noise-std 必须为有限非负数")
    n_train = int(args.samples * (1.0 - args.test_ratio))
    n_test = args.samples - n_train  # 剩余样本全部划到 test，保证总长度准确
    if min(n_train, n_test) < 1:
        raise ValueError("划分后训练集/测试集均至少需要一条样本")

    torch.set_num_threads(1)  # 微型 CPU 任务避免过多线程调度；不是 DataLoader 参数。
    torch.manual_seed(args.seed)
    inputs, targets = make_transition_data(args.samples, args.seed, args.noise_std)
    dataset = TransitionDataset(inputs, targets)
    train_set, test_set = random_split(
        dataset, [n_train, n_test],
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    assert set(train_set.indices).isdisjoint(test_set.indices)
    # 独立 generator：shuffle 的随机状态不影响初始化权重或划分。
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=not args.no_shuffle,
        generator=torch.Generator().manual_seed(args.seed + 2),
        num_workers=0, drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_set, batch_size=args.test_batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_set, batch_size=args.test_batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )

    # 生成规律是线性的，因此用最小模型突出数据管道。也可以替换为上一阶段的 MLP。
    # Linear 权重 [2, 3]，偏置 [2]，共 8 个可训练参数。
    model = nn.Linear(3, 2)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("PyTorch:", torch.__version__, "| device: cpu")
    print(f"Split: train={n_train}, test={n_test}")
    print(f"Train: batch_size={args.batch_size}, batches={len(train_loader)}, "
          f"shuffle={not args.no_shuffle}")
    print(f"Test : batch_size={args.test_batch_size}, batches={len(test_loader)}")
    print("Parameter updates per epoch:", len(train_loader))
    print("Last train batch size:", (n_train - 1) % args.batch_size + 1)
    initial_train_mse = evaluate(model, train_eval_loader, loss_fn)
    print(f"Initial train MSE: {initial_train_mse:.8f}")

    history = []
    for epoch in range(1, args.epochs + 1):
        online_train_mse = train_one_epoch(model, train_loader, loss_fn, optimizer)
        history.append({"epoch": epoch, "online_train_mse": online_train_mse})
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} | online train MSE={online_train_mse:.8f}")

    final_train_mse = evaluate(model, train_eval_loader, loss_fn)
    # 此处才第一次读取测试 batch 做模型评估；之后不再训练或选择模型。
    state_before_test = {key: value.clone() for key, value in model.state_dict().items()}
    final_test_mse = evaluate(model, test_loader, loss_fn)
    assert all(torch.equal(value, model.state_dict()[key])
               for key, value in state_before_test.items())
    print(f"Final fixed-model train MSE: {final_train_mse:.8f}")
    print(f"Final held-out test MSE    : {final_test_mse:.8f}")
    print(f"Noise variance (reference): {args.noise_std**2:.8f}")
    print("Model state unchanged during test: PASS")
    print("Learned weight:\n", model.weight.detach())
    print("Expected weight:\n", torch.tensor([[0.8, 0.2, 0.5], [-0.1, 0.9, -0.3]]))
    print("Learned bias:", model.bias.detach())

    new_inputs = torch.tensor([[1.0, -1.0, 0.5], [0.0, 0.0, 1.0]])
    noiseless_targets = torch.tensor([[0.85, -1.15], [0.5, -0.3]])
    model.eval()
    with torch.no_grad():
        predictions = model(new_inputs)
    print("New inputs:\n", new_inputs)
    print("Predictions:\n", predictions)
    print("Noiseless reference:\n", noiseless_targets)

    # 保存实验配置、固定划分、指标和权重，供复查；不需要这些文件也能学习数据管道。
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
        "torch_version": str(torch.__version__),
        "split": {"train_indices": train_set.indices, "test_indices": test_set.indices},
        "initial_train_mse": initial_train_mse,
        "final_train_mse": final_train_mse,
        "final_test_mse": final_test_mse,
        "noise_variance": args.noise_std ** 2,
        "total_parameter_updates": args.epochs * len(train_loader),
        "history": history,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(model.state_dict(), args.output_dir / "model_state.pt")
    print("Saved outputs:", args.output_dir.resolve())


if __name__ == "__main__":
    # Windows 使用 num_workers>0 时尤其需要这个入口保护。
    main()

