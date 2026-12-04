"""先观察数据，再训练。运行：python explore_data.py

演示：单样本与 batch、最后一个 batch、shuffle、成对打乱、
固定种子的 random_split，以及 Subset 索引。
本脚本不训练模型。
"""
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from dataset import TransitionDataset, make_transition_data


def demonstrate_batches() -> None:
    inputs, targets = make_transition_data(n_samples=10, noise_std=0.0)
    dataset = TransitionDataset(inputs, targets)
    sample_input, sample_target = dataset[0]
    print("\n[1] Dataset and automatic batching")
    print("len(dataset) =", len(dataset))
    print("Sample:", tuple(sample_input.shape), tuple(sample_target.shape))
    for drop_last in (False, True):
        loader = DataLoader(dataset, batch_size=4, shuffle=False,
                            drop_last=drop_last, num_workers=0)
        print(f"drop_last={drop_last}, len(loader)={len(loader)}")
        for step, (batch_inputs, batch_targets) in enumerate(loader, start=1):
            print(f"  batch {step}: input={tuple(batch_inputs.shape)}, "
                  f"target={tuple(batch_targets.shape)}")
        # next(iter(loader)) 每次都创建一个新迭代器；不能用它代替 for 循环取完整一轮。


def demonstrate_shuffle() -> None:
    print("\n[2] Observe shuffle through sample IDs")
    # 只为看清顺序，用 ID 充当输入，-10*ID 充当标签。
    # 真正训练仍然使用 TransitionDataset。
    ids = torch.arange(10)
    id_dataset = TensorDataset(ids, -10 * ids)
    for shuffle in (False, True):
        loader = DataLoader(
            id_dataset, batch_size=4, shuffle=shuffle, num_workers=0,
            generator=torch.Generator().manual_seed(123),
        )
        print("shuffle =", shuffle)
        for epoch in range(1, 3):
            batch_ids = []
            for sample_ids, labels in loader:
                assert torch.equal(labels, -10 * sample_ids)  # 配对始终一致
                batch_ids.append(sample_ids.tolist())
            print(f"  epoch {epoch}: {batch_ids}")
            assert sorted(i for batch in batch_ids for i in batch) == list(range(10))
    print("Each epoch covers all IDs once; input/target pairing: PASS")
    # generator 的随机状态会向前推进：两轮顺序通常不同，但重跑整个脚本能复现。


def demonstrate_split() -> None:
    print("\n[3] Reproducible train/test split")
    inputs, targets = make_transition_data(n_samples=10)
    dataset = TransitionDataset(inputs, targets)
    train_set, test_set = random_split(
        dataset, [8, 2], generator=torch.Generator().manual_seed(7)
    )
    same_train, same_test = random_split(
        dataset, [8, 2], generator=torch.Generator().manual_seed(7)
    )
    print("Train indices in original dataset:", train_set.indices)
    print("Test  indices in original dataset:", test_set.indices)
    print("Type:", type(train_set).__name__, type(test_set).__name__)
    print("len(train_set), len(test_set):", len(train_set), len(test_set))
    print("train_set[0] refers to dataset[index]:", train_set.indices[0])
    assert set(train_set.indices).isdisjoint(test_set.indices)
    assert set(train_set.indices) | set(test_set.indices) == set(range(10))
    assert train_set.indices == same_train.indices
    assert test_set.indices == same_test.indices
    print("Disjoint, complete, reproducible split: PASS")
    print("Note: independent transitions allow random split here; "
          "real trajectories may require splitting by episode or time.")


def main() -> None:
    demonstrate_batches()
    demonstrate_shuffle()
    demonstrate_split()


if __name__ == "__main__":
    main()

