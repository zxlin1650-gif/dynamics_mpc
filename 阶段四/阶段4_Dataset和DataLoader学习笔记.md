# 第四阶段：Dataset 和 DataLoader 学习笔记

本阶段把前一阶段的“张量直接训练”改成可扩展的数据管道。示例任务是一个人工生成的二维状态转移：

```text
input  = [x, y, action]
target = [next_x, next_y]
```

其中 `x, y` 是当前状态，`action` 是动作，目标是预测下一状态。完整代码在本目录：

- `dataset.py`：自定义 `TransitionDataset` 和人工数据生成；
- `explore_data.py`：观察单样本、batch、shuffle、划分；
- `train.py`：训练集/测试集划分和完整训练循环。

## 运行

在工作区根目录运行：

```bash
python pytorch_stage4_dataset_dataloader/dataset.py
python pytorch_stage4_dataset_dataloader/explore_data.py
python pytorch_stage4_dataset_dataloader/train.py
```

训练脚本还支持这些实验：

```bash
python pytorch_stage4_dataset_dataloader/train.py --batch-size 8 --epochs 80
python pytorch_stage4_dataset_dataloader/train.py --batch-size 819 --epochs 80
python pytorch_stage4_dataset_dataloader/train.py --no-shuffle
python pytorch_stage4_dataset_dataloader/train.py --test-ratio 0.3
```

默认脚本在 CPU 上运行，不依赖 NumPy、matplotlib 或 GPU。运行结果会保存到 `pytorch_stage4_dataset_dataloader/runs/default/`；这些输出是实验产物，不是理解 API 的必需品。

## 1. Dataset：索引到样本

`Dataset` 表示一个“可以按索引读取样本”的对象。最小 map-style Dataset 需要：

```python
class TransitionDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 样本数量

    def __getitem__(self, index):
        return input_tensor, target_tensor
```

在本示例中：

```python
dataset[0]
# (tensor([x, y, action]), tensor([next_x, next_y]))
```

单个输入形状是 `[3]`，单个目标形状是 `[2]`。完整数据集的张量形状分别是 `[N, 3]` 和 `[N, 2]`。

- `__len__` 返回样本数 `N`；
- `__getitem__` 取第 `index` 条，并且必须保持 input 与 target 的对应关系；
- Dataset 不负责训练、反向传播、参数更新，也不负责组成 batch。

这里在构造时统一成 `float32`，检查形状、长度和有限值，并 clone 一份数据，避免调用者之后修改原张量而改变数据集。

真实项目中，Dataset 也可以在 `__getitem__` 内读取文件、解码图片、做变换或从 replay buffer 取 transition。核心仍是：给定索引，返回一条可训练样本。

## 2. DataLoader：取样并组成 batch

```python
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    drop_last=False,
)
```

`DataLoader` 会调用 Dataset 的 `__getitem__`，把多条样本堆叠成 batch，并按配置控制顺序。

```python
for batch_inputs, batch_targets in loader:
    # batch_inputs.shape:  [B, 3]
    # batch_targets.shape: [B, 2]
    predictions = model(batch_inputs)
```

`B` 通常等于 `batch_size`，但最后一个 batch 可能更小。例子：10 条样本、`batch_size=4`：

```text
drop_last=False: [4, 4, 2]，共 3 个 batch，所有样本都保留
drop_last=True : [4, 4]，共 2 个 batch，最后 2 条被丢弃
```

`len(loader)` 是 batch 数，不是样本数。通常：

```text
len(loader) = ceil(N / batch_size)       # drop_last=False
len(loader) = floor(N / batch_size)      # drop_last=True
```

## 3. batch_size 是什么

`batch_size` 是一次前向计算、损失计算、反向传播和参数更新所使用的样本数。

```text
batch_size=1   一次看 1 条样本
batch_size=32  一次看 32 条样本
batch_size=N   一次看整个数据集
```

在默认训练脚本中，训练集是 819 条，`batch_size=32`，所以一轮有 26 次参数更新，最后一个 batch 有 19 条。

batch 越大：

- 单次矩阵运算通常更高效；
- 显存/内存占用更高；
- 每个 epoch 的更新次数更少；
- 梯度估计通常更平滑。

batch 越小：

- 内存压力更低；
- 每个 epoch 的更新次数更多；
- 梯度带有更强的 mini-batch 噪声；
- 可能更慢，也可能在某些任务中泛化更好。

实际大小取决于数据形状、模型、设备和实验效果。常见起点是 16、32、64 或 128。

### 为什么不能一次把所有数据都当成一个 batch

这不是 API 的绝对禁止，而是通常不适合大多数训练：

1. 所有样本和中间激活必须同时放进内存/显存，数据一大就会 OOM。
2. 每个 epoch 只有一次参数更新，优化反馈慢。
3. 不能通过 mini-batch 的不同样本组合获得更频繁的更新。
4. 全量梯度和小批量梯度的优化行为不同；许多任务使用 mini-batch 更容易训练。

小型数据集、调试形状或做全量梯度实验时，`batch_size=N` 可以使用。关键是把它看成资源和优化策略的选择。

## 4. 为什么训练集通常 shuffle=True

训练数据可能按时间、类别、文件名、采集批次或 episode 排列。如果不打乱，一个 batch 可能全是非常相似的样本，连续更新会受到局部顺序影响。

`shuffle=True` 通常会在每个 epoch 开始时重新排列训练索引：

- 每个样本仍然出现一次；
- input 和 target 仍然成对；
- 不改变数据内容；
- 只改变读取顺序；
- 每个 epoch 的 batch 组合通常不同。

`explore_data.py` 用样本 ID 演示了这个过程。它还检查了标签是否仍等于 `-10 * id`，说明打乱的是样本索引，而不是把输入和标签分别独立打乱。

什么时候不能直接打乱？时间序列预测、需要因果顺序的在线数据、某些顺序模型，或必须按 episode 读取的任务，都要根据任务设计采样器。更常见的强化学习情况是：transition 可以随机采样，但训练集与测试集最好按 episode 或时间段隔离，避免相邻帧泄漏。

## 5. 训练集和测试集

```python
train_set, test_set = random_split(
    dataset,
    [n_train, n_test],
    generator=torch.Generator().manual_seed(43),
)
```

`random_split` 返回的是 `Subset`，它保存原数据集和一组索引。训练集与测试集不重叠，但仍指向同一个底层 Dataset。

固定 generator 种子可以复现划分。示例明确检查：

- 两组索引不相交；
- 并集覆盖全部样本；
- 相同种子得到相同索引。

独立、同分布的人工 transition 可以这样随机划分。若数据来自连续轨迹，不要把相邻帧随机分到两边，否则训练集可能包含测试集下一帧的近邻信息。此时按 episode 或按时间段划分更可靠。

较完整的项目一般是：

```text
train       用于 loss.backward() 和 optimizer.step()
validation  用于选择超参数、早停、选择 checkpoint
test        训练结束后做最终泛化评估
```

本阶段只实现 train/test；如果你根据测试结果反复改模型，测试集事实上已经参与决策，应增加 validation，并把测试集留到最后。

## 6. 训练循环：只有训练集更新参数

```python
for batch_inputs, batch_targets in train_loader:
    optimizer.zero_grad()
    predictions = model(batch_inputs)
    loss = loss_fn(predictions, batch_targets)
    loss.backward()
    optimizer.step()
```

顺序含义：

1. 取一批样本；
2. 前向计算；
3. 计算损失；
4. 清除上一批累积的梯度；
5. 反向传播得到参数梯度；
6. 优化器更新参数。

默认训练模型是 `nn.Linear(3, 2)`。因为生成规律是线性的，8 个参数足够学习：

```text
next_x =  0.8*x + 0.2*y + 0.5*action
next_y = -0.1*x + 0.9*y - 0.3*action
```

噪声标准差默认 0.03，所以最终测试 MSE 接近 `0.03**2 = 0.0009` 是合理的，不应期待误差精确为零。

训练函数按样本数加权记录一轮 loss：

```python
total_loss += loss.item() * actual_batch_size
total_samples += actual_batch_size
epoch_loss = total_loss / total_samples
```

这样最后一个较小 batch 不会和完整 batch 被错误地等权平均。

## 7. 为什么测试集不能参与参数更新

测试集的意义是估计模型对未见数据的泛化能力。测试阶段应固定参数：

```python
@torch.no_grad()
def evaluate(model, test_loader, loss_fn):
    model.eval()
    ...
```

必须做到：

- 不对测试 batch 调 `loss.backward()`；
- 不对测试 batch 调 `optimizer.step()`；
- 不根据测试误差反复选择学习率、网络结构或 epoch；
- 预处理统计量（如均值和标准差）从训练集估计后再应用到测试集。

如果测试标签影响了参数或超参数，测试误差就不再是独立评估，会偏乐观。

`model.eval()` 和 `torch.no_grad()` 是不同概念：

- `model.eval()` 切换 Dropout、BatchNorm 等层的行为；
- `torch.no_grad()` 关闭梯度图，减少评估时的内存和计算；
- 二者通常一起使用。

本示例保存测试前的 `state_dict`，测试后逐项检查参数未改变，输出 `Model state unchanged during test: PASS`。

## 8. 常见错误

### 把单样本和 batch 混淆

```text
dataset[0]              input=[3], target=[2]
next(iter(loader))      input=[B,3], target=[B,2]
```

模型的 `nn.Linear(3, 2)` 接收最后一维为 3 的输入，batch 维度可以是任意 B。

### input 和 target 被分别打乱

不能分别调用两次随机排列。必须打乱同一组索引，或让 DataLoader 接管索引。否则模型会看到错误的 input/label 配对，训练目标失真。

### 漏掉 zero_grad

PyTorch 默认累加梯度；忘记 `optimizer.zero_grad()` 会让当前更新混入之前 batch 的梯度。

### 评估时没有 no_grad

不反向传播不等于不构图。没有 `torch.no_grad()` 时，评估前向仍可能保存计算图，浪费内存。

### 把 `len(dataset)` 当成 batch 数

`len(dataset)` 是样本数，`len(loader)` 才是 batch 数。

### Windows 多进程 DataLoader 问题

本示例用 `num_workers=0`，最适合初学和 Windows。若提高 worker 数，保留：

```python
if __name__ == "__main__":
    main()
```

并逐步验证性能；worker 越多不一定越快。

## 9. 通关自测

先自己回答，再对照：

1. 为什么不能一次把所有数据都作为一个 batch？
2. `batch_size=32` 对一次参数更新意味着什么？
3. 训练集为什么通常 `shuffle=True`？
4. 什么情况下训练数据不应直接 shuffle？
5. 测试集为什么不能参与参数更新？
6. 100 个样本、`batch_size=32`、`drop_last=False` 有几个 batch？最后一个多大？
7. `model.train()`、`model.eval()`、`torch.no_grad()` 分别解决什么问题？
8. 为什么测试集按 episode 划分有时比随机划分更合理？

答案要点：

1. 可能超出内存，更新次数少，优化行为不同；小型调试可以全量 batch。
2. 一次取 32 条样本完成前向、反向和一次参数更新。
3. 减少顺序相关性和局部样本相关性。
4. 时间序列、因果顺序或按 episode 读取的任务。
5. 会污染独立泛化评估。
6. 4 个 batch，大小为 32、32、32、4。
7. `train()` 为训练行为，`eval()` 为评估行为，`no_grad()` 关闭评估梯度图。
8. 相邻帧高度相关，随机划分会让测试集信息以近邻形式泄漏进训练集。

## 10. 推荐练习

1. 把 batch size 改成 1、8、128，观察 batch 数和收敛速度。
2. 用 `--no-shuffle` 对比训练结果；再修改生成数据让样本明显有序。
3. 修改 `--test-ratio`，观察测试集大小和指标波动。
4. 修改 `make_transition_data` 中的系数，确认模型能学到新规律。
5. 将 `nn.Linear(3, 2)` 换成上一阶段的 MLP，比较模型容量。
6. 增加 validation 集，只根据 validation 选择 epoch，测试集只在最后评估一次。
7. 写一个按 episode 划分的 Dataset，比较随机 transition 划分与 episode 划分。

官方参考：[数据集和 DataLoader](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

## 11. 建议的第 6 天学习安排

不必一开始就读完所有参数。建议用 3～4 小时完成一轮学习：

| 顺序 | 时间参考 | 做什么 | 完成标志 |
|---|---:|---|---|
| 1 | 15 分钟 | 回忆前向、loss、反向、更新 | 能写出最小训练循环 |
| 2 | 30 分钟 | 阅读并运行 dataset.py | 会解释两个特殊方法 |
| 3 | 30 分钟 | 阅读 explore_data.py | 能预测每个 batch 的大小 |
| 4 | 40 分钟 | 阅读并运行 train.py | 能定位唯一的 optimizer.step() |
| 5 | 40 分钟 | 修改 batch size 和样本数量 | 会计算每轮更新次数 |
| 6 | 30 分钟 | 自己重写最小 Dataset | 不照抄也能运行 |
| 7 | 20 分钟 | 口头回答通关问题 | 每题能解释原因和例外 |

第一遍先跑代码，看形状；第二遍看下面的逐段解释；第三遍关闭参考代码自己写。理解数据如何流动，比记住所有参数更重要。

## 12. 先区分六个经常混淆的对象

| 对象 | 本阶段的具体例子 | 它表示什么 |
|---|---|---|
| 特征 feature | x、y、action | 一条输入里的不同量 |
| 样本 sample | ([0.5, 1.0, -0.2], [0.5, 0.91]) | 一条输入与对应目标 |
| 数据集 dataset | 1024 对 transition | 全部可索引的样本 |
| 批次 batch | 32 对 transition | 当前一起送入模型的样本 |
| 迭代 iteration/step | 对当前 batch 做一次训练 | 本例通常对应一次更新 |
| 轮次 epoch | 完整遍历一次训练集 | 本例包含 26 个训练 step |

表中的目标使用无噪声公式：

```text
next_x = 0.8*0.5 + 0.2*1.0 + 0.5*(-0.2) = 0.50
next_y = -0.1*0.5 + 0.9*1.0 - 0.3*(-0.2) = 0.91
```

注意：一条 transition 包含 3 个输入特征和 2 个目标值，仍然只算“一条样本”。

一个 batch 有 32 条样本，输入张量一共有 96 个数，不能因此说 batch size 是 96。

本例没有梯度累积，也没有有放回采样，因此通常可以说“一次 step = 一次参数更新”和“一轮看完所有训练样本一次”。未来使用梯度累积、特殊 sampler 或分布式训练时，这些关系可能改变。

## 13. 用一条完整的数据路径理解三个脚本

```text
make_transition_data()
    │
    ├── inputs  [1024, 3]
    └── targets [1024, 2]
                │
                ▼
TransitionDataset(inputs, targets)
                │
                ▼
random_split：固定成员归属
    │                              │
    ▼                              ▼
train_set：819 条               test_set：205 条
    │                              │
    ▼                              ▼
train_loader                    test_loader
batch_size=32                   batch_size=128
shuffle=True                    shuffle=False
    │                              │
    ▼                              ▼
[B,3] → model → [B,2]          [B,3] → model → [B,2]
    │                              │
loss.backward()                 仅计算指标
optimizer.step()                no_grad + eval
```

有两件事始终独立：

1. 划分：决定“哪些样本允许参与训练”。
2. shuffle：决定“训练集内部按什么顺序读取”。

把同一个 Dataset 创建成两个 DataLoader，不等于划分了训练集和测试集：

```python
# 错误的“划分”：两个 loader 都会读取同一批完整数据。
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(dataset, batch_size=128, shuffle=False)
```

正确做法是先获得不同的 train_set/test_set，再分别创建 loader。

## 14. Dataset 类逐段理解

### 14.1 类继承与初始化

```python
class TransitionDataset(Dataset):
    def __init__(self, inputs, targets):
        super().__init__()
        self.inputs = inputs
        self.targets = targets
```

- `Dataset` 是 PyTorch 提供的基类。
- `self.inputs` 和 `self.targets` 是数据集保存的数据。
- 在构造时保存数据，不是在每次索引时重新随机生成目标。
- `super().__init__()` 调用父类初始化，是规范的继承写法。

这个简化版本适合先理解；项目中的完整版本额外做了类型、形状和有效值检查。

如果你让 `__getitem__` 每次生成新的独立 target，模型即使两次看到同一个 input，也会对应完全不同的规律，可能根本无法学习。数据增强可以在读取时随机执行，但它必须遵守任务语义，例如输入和标签做匹配的几何变换。

### 14.2 为什么 __len__ 返回 N

```python
def __len__(self):
    return len(self.inputs)
```

对于形状为 `[1024, 3]` 的张量，`len(self.inputs)` 为 1024。

常见错误是：

```python
return self.inputs.shape[1]  # 错误：得到 3，只有特征数量
return self.inputs.numel()   # 错误：得到 3072，数的是元素
```

DataLoader 需要知道有多少个“可读取的样本索引”。它并不需要 `__len__` 告诉它一条样本里有几个浮点数。

### 14.3 为什么两个张量必须使用同一个 index

```python
def __getitem__(self, index):
    return self.inputs[index], self.targets[index]
```

这条对应关系是监督学习成立的基础。DataLoader 可以随机选择 index，但使用同一个 index 读取 input 和 target，因此配对保持不变。

下面这种做法会破坏监督信号：

```python
# 错误示意：输入第 i 条，标签却是另一条。
return self.inputs[index], self.targets[(index + 1) % len(self)]
```

你不需要手动调用 `dataset.__getitem__(0)`，正常写 `dataset[0]` 即可；同理，`len(dataset)` 会调用 `__len__`。

### 14.4 Dataset、TensorDataset、Subset 的关系

`TensorDataset` 可以把已存在的张量快速包装起来：

```python
from torch.utils.data import TensorDataset
dataset = TensorDataset(inputs, targets)
```

对于当前“张量已经在内存中”的数据，自定义 Dataset 和 TensorDataset 都能工作。这里特意实现自定义类，是为了练习将来按文件或轨迹读取数据时所需的接口。

`Subset` 是原 Dataset 的一个索引子集：

```python
train_set.dataset   # 原始 dataset
train_set.indices   # 训练样本对应的原始索引
train_set[0]        # 原 dataset 中 train_set.indices[0] 那一条
```

`train_set[0]` 的 0 是子集内部索引，不一定是原数据集中的第 0 条。

因为 Subset 共用底层 Dataset，对原 Dataset 的数据或公共 transform 做修改可能同时影响两个子集。当前示例没有随机 transform，因此没有这个问题；以后训练增强和测试变换不同时，需要设计独立包装。

## 15. 张量形状：把每一维都说清楚

### 15.1 原始数据

```python
states.shape   # [N, 2]
actions.shape  # [N, 1]
inputs = torch.cat([states, actions], dim=1)
inputs.shape   # [N, 3]
```

`dim=1` 表示沿列方向拼接：

```text
states                 actions       inputs
[x0, y0]               [a0]          [x0, y0, a0]
[x1, y1]       +       [a1]     →    [x1, y1, a1]
[x2, y2]               [a2]          [x2, y2, a2]
```

如果沿 `dim=0` 拼接，这些张量的列数不同，无法得到想要的结果。

### 15.2 为什么代码使用 0:1 而不是 0

```python
x = inputs[:, 0]    # [N]，去掉了列维度
x = inputs[:, 0:1]  # [N, 1]，保留列维度
```

两种写法都能使用，但形状不同。当前生成函数使用 `[N,1]`，便于用 `torch.cat(..., dim=1)` 拼成 `[N,2]` 的目标。

不理解时，先在 Python 中运行：

```python
a = torch.arange(12).reshape(4, 3)
print(a)
print(a[:, 0].shape)
print(a[:, 0:1].shape)
```

### 15.3 默认 batch 如何拼起来

如果 Dataset 返回两个张量：

```text
第 0 条：[3], [2]
第 1 条：[3], [2]
第 2 条：[3], [2]
第 3 条：[3], [2]
```

DataLoader 的默认 collate 逻辑会分别堆叠输入和目标：

```text
4 条输入 → [4,3]
4 条目标 → [4,2]
```

可以近似理解为：

```python
batch_inputs = torch.stack([sample[0] for sample in samples], dim=0)
batch_targets = torch.stack([sample[1] for sample in samples], dim=0)
```

通常无需自己写 `collate_fn`。若一批句子长度各不相同，默认堆叠无法得到矩形张量，才需要 padding 或自定义 collate。

默认 collate 不保证返回类型与你的单样本 tuple 完全相同，因此迭代时直接解包 `batch_inputs, batch_targets`，无需假设 batch 容器一定是 tuple。

### 15.4 模型和 loss 的形状

```text
batch_inputs        [B,3]
Linear.weight       [2,3]
Linear.bias         [2]
predictions         [B,2]
batch_targets       [B,2]
MSELoss             []，标量
```

`nn.Linear(3,2)` 实际执行：

```python
predictions = batch_inputs @ weight.T + bias
```

输入和 target 的 batch 大小应一致，预测和 target 的完整形状最好严格相同。

不要依赖自动广播“凑”出结果。例如预测 `[B,1]`、目标 `[B]` 时，广播可能形成 `[B,B]` 的错误比较；出现 MSE 形状警告应先修复数据形状。

### 15.5 action 的语义

本例的 action 是 `[-1,1]` 之间的一个连续控制量，因此直接作为浮点特征。

若 action 表示“上、下、左、右”这样的离散类别，直接用 0、1、2、3 会引入任意的数值距离关系。通常应考虑 one-hot 或 embedding。此时输入特征维度也会变化，不能照搬 `in_features=3`。

## 16. 一轮究竟更新多少次参数

默认：

```text
N_total = 1024
N_train = int(1024 * 0.8) = 819
N_test  = 1024 - 819 = 205
B_train = 32
steps_per_epoch = ceil(819 / 32) = 26
```

前 25 个 batch 各 32 条，共 800 条；最后一批 19 条。

训练 80 个 epoch：

```text
total_updates = 80 * 26 = 2080
```

测试批次与训练批次独立：

```text
B_test = 128
test_batches = ceil(205 / 128) = 2
test_batch_sizes = [128,77]
```

测试批次大小可以比训练批次大，因为不需要保存反向传播所需的中间图。但仍要以设备内存为限。

### 16.1 batch size、学习率、epoch 要一起理解

改变 batch size 后，即使 epochs 相同，参数更新总数也会改变：

| 训练样本数 | batch_size | 每轮更新次数 | 80 轮的更新次数 |
|---:|---:|---:|---:|
| 819 | 1 | 819 | 65520 |
| 819 | 8 | 103 | 8240 |
| 819 | 32 | 26 | 2080 |
| 819 | 128 | 7 | 560 |
| 819 | 819 | 1 | 80 |

因此，看到小 batch 在相同 epoch 下训练误差更低，不能直接得出“小 batch 必然更好”。它可能只是做了更多次更新。

比较性能时要先明确控制什么：

- 相同 epoch：每条数据被使用次数相近；
- 相同更新次数：优化步数相同；
- 相同训练时间：计算预算相同。

三种比较回答的是不同问题。学习阶段先观察训练 loss 与更新次数即可；系统选择 batch size 时，再用 validation 评估泛化，最后使用 test。

### 16.2 mini-batch 梯度的数学含义

对于一批 B 条样本，每条预测有 2 个输出，默认 MSE 为：

```text
L_batch = 所有 B*2 个预测误差平方的总和 / (B*2)
```

`loss.backward()` 求的是这一批平均损失对模型参数的梯度。它不是“先把 B 条样本的 x/y/action 数值平均，再预测一次”。

模型仍然分别预测 B 条样本，最后在损失层把误差归约成一个标量。

### 16.3 小 batch 不保证更快或泛化更好

batch_size=1 虽然每次占用低，但会产生很多 Python 循环和小矩阵计算，设备可能利用不足。

大 batch 可以高效执行矩阵运算，但可能需要调整学习率、训练时长等。不要把“batch 越小越好”或“越大越好”当作规则。

全量 batch 并非必然收敛慢；对于某些小型凸优化问题，它很合适。我们采用 mini-batch，是为了获得通用的数据和计算组织方式。

## 17. 每轮 shuffle、随机种子和迭代器

### 17.1 shuffle 不等于重新划分数据集

`random_split` 只在训练前调用一次，训练集成员保持不变。`shuffle=True` 只重新排列训练集内部索引。

不要在每个 epoch 重新执行 random_split，否则昨天属于测试集的样本今天可能参与训练，破坏评估隔离。

### 17.2 不要分别打乱输入和目标

安全方式：

```python
permutation = torch.randperm(len(inputs))
inputs = inputs[permutation]
targets = targets[permutation]
```

不安全方式：

```python
inputs = inputs[torch.randperm(len(inputs))]
targets = targets[torch.randperm(len(targets))]
```

后者两次排列不同，样本会错配。DataLoader 的 shuffle 替你管理共同索引。

### 17.3 固定随机种子不代表每个 epoch 一模一样

```python
generator = torch.Generator().manual_seed(123)
loader = DataLoader(dataset, shuffle=True, generator=generator, batch_size=4)

for epoch in range(2):
    for batch in loader:
        ...
```

同一个 generator 的状态会随随机操作向前推进。因此不同 epoch 通常顺序不同，但重新运行整个程序通常得到相同的两轮顺序。

如果你在每轮开头把同一个种子重新设为 123，就可能让顺序重复。本例不这样做。

小数据集的两个随机排列也有可能恰好相同，所以“两轮顺序必须不同”不是应强制断言的性质。真正应检查的是配对正确和样本覆盖。

### 17.4 数据生成、划分、shuffle 的随机性是三件事

训练脚本使用：

```text
seed       生成人工数据，同时初始化全局模型随机性
seed+1     划分训练集和测试集
seed+2     训练 DataLoader 的 shuffle
```

使用独立 generator 可以减少随机操作之间的相互影响，便于调试。例如你观察了一次训练 batch，不会因此改变模型权重初始化的全局随机序列。

固定种子有助于本环境复现，不承诺跨 PyTorch 版本、设备和所有算子逐位完全相同。

### 17.5 iter 和 next

```python
iterator = iter(loader)
first_batch = next(iterator)
second_batch = next(iterator)
```

这会依次取第一批和第二批。遍历结束时，`next(iterator)` 会抛出 `StopIteration`，for 循环会自动处理。

常见调试陷阱：

```python
for step in range(len(loader)):
    batch = next(iter(loader))  # 每次都重新创建迭代器
```

这不是正确的整轮训练方式：

- shuffle=False 时会不断取第一批；
- shuffle=True 时每次取一个新排列的第一批，不保证覆盖全部样本。

训练直接使用 `for batch in loader`。

## 18. 指标统计：为什么不能简单平均各 batch 的 loss

假设共有 10 条样本，batch 大小为 4、4、2，三个 batch 的平均 loss 分别是 1、1、10。

错误的简单平均：

```text
(1 + 1 + 10) / 3 = 4
```

正确的按样本数加权平均：

```text
(1*4 + 1*4 + 10*2) / 10 = 2.8
```

最后 2 条样本应该占 20% 的权重，不能因为它们组成一个 batch 就占三分之一。

本例每条样本的输出数固定为 2，且 MSELoss 默认 reduction='mean'，所以按样本数加权是正确的。如果未来有 mask、变长输出、样本权重或 reduction='sum'，指标的分母也应相应修改。

### 18.1 online train MSE 和最终训练 MSE 不完全一样

训练循环中：

```text
第 1 批用参数 θ0 计算 loss，更新到 θ1
第 2 批用参数 θ1 计算 loss，更新到 θ2
……
```

因此一轮收集到的 training loss，来自模型在不同时间的不同参数。

`evaluate(model, train_eval_loader, ...)` 则使用训练结束后的固定模型，重新遍历训练集。

训练脚本因此分别打印：

- online train MSE：训练过程中随更新收集的误差；
- final fixed-model train MSE：最终固定参数对训练集的误差；
- final held-out test MSE：同一个最终模型对测试集的误差。

不能要求 online train MSE 必须大于、等于或小于 final train MSE。存在标签噪声、随机顺序和固定学习率时，后期略有波动也正常。

## 19. train、eval、no_grad：分别改变了什么

| 操作 | 改变层的训练/评估行为 | 关闭梯度图 | 更新参数 |
|---|---|---|---|
| model.train() | 是，设为训练模式 | 否 | 否 |
| model.eval() | 是，设为评估模式 | 否 | 否 |
| torch.no_grad() | 否 | 是 | 本身不执行更新 |
| loss.backward() | 否 | 否，计算梯度 | 否 |
| optimizer.step() | 否 | 否 | 是，使用已有梯度 |

`eval()` 不等于“冻结参数”。如果只调用 model.eval()，随后仍计算 loss.backward() 和 optimizer.step()，参数依然可能更新。

`no_grad()` 也不自动清空已有梯度：如果你错误地保留旧梯度并调用 optimizer.step()，仍可能更新参数。因此评估函数根本不接收或使用 optimizer，是一个清楚的结构设计。

对于包含 BatchNorm 的模型，仅使用 no_grad 而不使用 eval，运行均值等 buffer 仍可能在训练模式前向中变化。两者通常配套使用。

每轮重新调用 model.train()，是因为上次 evaluate 可能已将模型切到 eval 模式。

默认 nn.Linear 没有 Dropout 或 BatchNorm，所以 train/eval 的数值行为相同。保留这些调用，是为了将来更换模型时仍然正确。

## 20. 测试集泄漏不止 backward 一种

以下做法都会让测试评估失去原本的独立性：

| 行为 | 问题 | 建议 |
|---|---|---|
| 对 test loss 做 backward/step | 直接用测试标签训练 | 仅在 train 更新 |
| 看 test 后反复改学习率 | 测试集参与超参数选择 | 用 validation |
| 用 test loss 选择“最佳轮次” | 测试集参与 checkpoint 选择 | 用 validation |
| 用全部数据统计标准化均值 | 测试分布进入预处理拟合 | 只从 train 拟合 |
| 重复/相邻轨迹分到 train/test | 两组样本高度相关 | 去重、按组或时间划分 |
| 每轮重新划分 train/test | 同一批数据轮流参与训练 | 开始时固定划分 |

### 20.1 标准化为什么只拟合训练集

本例特征尺度本来很接近，不需要标准化。未来若 x 是几千、action 只有 0.1，可以考虑：

```python
# 假设 dataset 是本例的 TransitionDataset，train_set/test_set 为 Subset。
train_inputs = dataset.inputs[train_set.indices]
mean = train_inputs.mean(dim=0, keepdim=True)
std = train_inputs.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)

normalized_train = (train_inputs - mean) / std
normalized_test = (dataset.inputs[test_set.indices] - mean) / std
```

两边都用训练集的 mean/std。不要分别用测试集均值把测试集“单独归一化”，那会改变推理时的预处理规则。

更复杂的数据管道可把这些已拟合的统计量保存成 transform；预测新数据时仍使用同一份统计量。

### 20.2 为什么轨迹尤其要谨慎

连续轨迹可能是：

```text
transition 0: s0, a0 -> s1
transition 1: s1, a1 -> s2
transition 2: s2, a2 -> s3
```

相邻 transition 不仅相似，还共享状态。随机分到两侧时，测试结果可能过于乐观，尤其无法代表“对全新轨迹/新环境”的泛化。

常见策略：

- 多条 episode：先划分 episode_id，再展开各自 transition；
- 预测未来时段：按时间划分，必要时留间隔；
- 多个机器人/用户/场景：按 group 划分。

哪种最好取决于你到底想测试什么。当前生成器是独立抽样，不存在共享连续轨迹的问题。

## 21. 直接增加验证集的参考写法

当你开始挑选网络结构、学习率或训练轮数，就用三份数据：

```python
n = len(dataset)
n_train = int(n * 0.7)
n_val = int(n * 0.15)
n_test = n - n_train - n_val

train_set, val_set, test_set = torch.utils.data.random_split(
    dataset,
    [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(43),
)

train_loader = DataLoader(
    train_set, batch_size=32, shuffle=True,
    generator=torch.Generator().manual_seed(44),
    num_workers=0,
)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
```

保存最佳 validation 模型：

```python
import copy

best_val_loss = float("inf")
best_state = None

for epoch in range(80):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss = evaluate(model, val_loader, loss_fn)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
test_loss = evaluate(model, test_loader, loss_fn)  # 选好模型后评估一次
```

注意使用 deepcopy：单独 `best_state = model.state_dict()` 得到的字典含有对模型张量的引用；继续训练可能让“保存的最佳状态”跟着改变。

这里只保存最佳权重用于最终预测。如果要从最佳轮次继续恢复训练，还应一并保存 optimizer 状态等信息。当前阶段先理解 train/validation/test 的职责即可。

## 22. DataLoader 参数速查

| 参数 | 本例设置 | 初学时怎么理解 |
|---|---|---|
| dataset | train_set 或 test_set | 从哪里读取样本 |
| batch_size | train=32、test=128 | 每批最多多少条样本 |
| shuffle | train=True、test=False | 每轮是否重排索引 |
| drop_last | False | 是否丢掉最后不完整 batch |
| num_workers | 0 | 是否用子进程加载数据 |
| generator | 固定种子的 Generator | 控制 shuffle 等随机操作 |
| collate_fn | 默认 | 如何把多条样本拼成 batch |
| pin_memory | 默认 False | GPU 数据传输优化，当前不需要 |
| sampler | 默认 | 更精细地指定取样索引策略 |

补充：

- `num_workers=0` 表示主进程读取数据，不代表不读取数据。
- Dataset 负责数据在哪里；DataLoader 不会自动把张量移到 GPU。
- GPU 训练需要模型和 batch 都在同一设备。
- pin_memory 不会直接把数据放到 GPU，也不是“显存开关”。
- 自定义 sampler 时，通常不能同时要求 shuffle=True；采样顺序由 sampler 决定。
- 当前为 map-style Dataset；流式数据还有 IterableDataset，不是今天必须掌握的内容。

数据少而且已经在内存时，多 worker 的进程开销可能比收益更大。先用 0 跑通，再测实际瓶颈。

### GPU 迁移的最小改法（可选）

当前没有 GPU 也能完成所有学习，不需要为了本例安装 CUDA。

将来有 GPU 时，可以这样修改：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Linear(3, 2).to(device)

for batch_inputs, batch_targets in train_loader:
    batch_inputs = batch_inputs.to(device)
    batch_targets = batch_targets.to(device)
    ...
```

evaluate 内部也要移动两者；Dataset 中的原始大数据通常仍保留在 CPU，只把当前 batch 移到 GPU。

这也说明：mini-batch 训练并不要求把整个 Dataset 都放进显存。

## 23. 一份可以从零手敲的最小整合示例

下面省略了命令行、结果保存和详细校验，只保留本阶段的主线。它是独立参考片段，不需要替换项目中的完整脚本。

```python
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


class TransitionDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs.float()
        self.targets = targets.float()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


def main():
    torch.manual_seed(42)
    inputs = torch.rand(1000, 3) * 2 - 1
    x, y, action = inputs[:, 0], inputs[:, 1], inputs[:, 2]
    targets = torch.stack([
        0.8*x + 0.2*y + 0.5*action,
        -0.1*x + 0.9*y - 0.3*action,
    ], dim=1)

    dataset = TransitionDataset(inputs, targets)
    train_set, test_set = random_split(
        dataset, [800, 200],
        generator=torch.Generator().manual_seed(43),
    )
    train_loader = DataLoader(
        train_set, batch_size=32, shuffle=True,
        generator=torch.Generator().manual_seed(44),
    )
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

    model = nn.Linear(3, 2)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    for epoch in range(50):
        model.train()
        for batch_inputs, batch_targets in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_inputs)
            loss = loss_fn(predictions, batch_targets)
            loss.backward()
            optimizer.step()

    model.eval()
    squared_error_sum = 0.0
    element_count = 0
    with torch.no_grad():
        for batch_inputs, batch_targets in test_loader:
            predictions = model(batch_inputs)
            squared_error_sum += ((predictions - batch_targets)**2).sum().item()
            element_count += batch_targets.numel()

    print("test MSE =", squared_error_sum / element_count)


if __name__ == "__main__":
    main()
```

这里用“误差平方总和 / 输出元素总数”计算 MSE，与完整脚本按样本数加权的 mean MSE 在固定输出维度下等价。

这段最小示例没有标签噪声；完整脚本默认有 0.03 标准差噪声。两者最终 MSE 的量级可能不同，不要直接把它们当作同一个实验。

## 24. 实际运行结果与解读

本次验证环境：

```text
Python 3.12.9
PyTorch 2.15.0+cpu
CPU
```

默认训练运行结果：

```text
Split: train=819, test=205
Train: batch_size=32, batches=26, shuffle=True
Test : batch_size=128, batches=2
Last train batch size: 19
Initial train MSE: 1.25105350
epoch=  1 | online train MSE=0.46594651
epoch= 20 | online train MSE=0.00096859
epoch= 40 | online train MSE=0.00102135
epoch= 60 | online train MSE=0.00103744
epoch= 80 | online train MSE=0.00108053
Final fixed-model train MSE: 0.00105401
Final held-out test MSE    : 0.00112751
Noise variance (reference): 0.00090000
Model state unchanged during test: PASS
```

学习到的权重：

```text
[ 0.8078, 0.1989,  0.4925]
[-0.1020, 0.9023, -0.2947]
```

真实权重：

```text
[ 0.8000, 0.2000,  0.5000]
[-0.1000, 0.9000, -0.3000]
```

两者接近，说明模型利用 Dataset 和 DataLoader 提供的样本学到了映射。因为有标签噪声、有限训练样本和优化波动，系数不必完全相同。

MSE 的平方根约为 0.0336，表示每个输出坐标的 RMSE 约为这个量级；这是相对指标，不代表每条样本误差都一样。

测试集有限，所以 noise variance=0.0009 只是理想条件下期望误差的参考值，不是每次测试必然达到的精确下界。

本次还运行了：

- 无噪声单样本公式配对检查；
- 10 条样本 batch_size=4 的保留/丢弃尾批演示；
- shuffle 后标签配对和每轮全覆盖检查；
- 固定种子划分的互斥性、完整性和复现性检查；
- 三个脚本的 Python 语法编译检查。

这些数字是一次实际运行的结果，不要求其他环境逐位一致。理解形状、职责和隔离方式，才是本阶段通关重点。

## 25. 练习题：先预测，再运行

### 练习 A：手算 batch

训练集 101 条，batch_size=16。

1. drop_last=False 有多少批？
2. 最后一批多少条？
3. drop_last=True 会使用多少条样本？
4. 训练 10 轮，各有多少次更新？

答案：

```text
1. ceil(101/16) = 7 批
2. 101 - 6*16 = 5 条
3. 6*16 = 96 条
4. 保留尾批 70 次；丢弃尾批 60 次
```

### 练习 B：判断谁会更新参数

```python
model.eval()
loss = loss_fn(model(batch_inputs), batch_targets)
loss.backward()
optimizer.step()
```

问：因为调用了 eval，所以参数不会更新吗？

答：仍然会更新。eval 只切换层的行为，不阻止计算梯度或 optimizer.step。

### 练习 C：找出数据泄漏

```python
for epoch in range(100):
    train_one_epoch(model, train_loader, loss_fn, optimizer)
    test_loss = evaluate(model, test_loader, loss_fn)
    if test_loss < best:
        best = test_loss
        save_model()
```

问：虽然 evaluate 没有 backward，为什么仍有问题？

答：用 test 选择了 checkpoint；测试集参与模型选择。应该使用 validation。

### 练习 D：自己实现 Dataset

不要查看 dataset.py，重新实现：

```python
class MyTransitionDataset(torch.utils.data.Dataset):
    def __init__(self, inputs, targets):
        # TODO：保存 input 和 target，检查长度相同
        ...

    def __len__(self):
        ...

    def __getitem__(self, index):
        ...
```

至少验证：

```python
assert len(dataset) == 10
one_input, one_target = dataset[0]
assert one_input.shape == (3,)
assert one_target.shape == (2,)
```

然后创建 batch_size=4 的 loader，打印完整一轮的三个 batch。能够做到这一步，比只是运行现成代码更有价值。

### 练习 E：换成 MLP

把训练脚本的模型替换成：

```python
model = nn.Sequential(
    nn.Linear(3, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
)
```

模型变了，Dataset 和 DataLoader 不需要改，因为输入/输出接口仍是 [B,3] → [B,2]。

当前规律是线性的，MLP 不一定比 Linear 更好。这项练习用于理解“数据接口与模型结构相互独立”，而不是证明模型越大越好。

如需调 hidden_dim、lr、epochs，请先增加 validation。

## 26. 排错时按这个顺序检查

1. 先不训练，打印 len(dataset) 和 dataset[0]。
2. 检查 inputs/targets 的 dtype，默认模型期望 float32。
3. 打印一个 batch 的 shape，确认 [B,3] 与 [B,2]。
4. 单独执行 predictions = model(batch_inputs)，确认输出 [B,2]。
5. 确认 loss 是标量且为有限数。
6. 确认只有训练函数调用 backward 和 step。
7. 检查 train/test 索引不相交。
8. 最后才观察 loss 是否随训练下降。

典型问题：

| 现象 | 优先检查 |
|---|---|
| mat1 and mat2 shapes cannot be multiplied | 输入最后一维是否为 3 |
| Float/Double 类型不一致 | 数据是否为 float32 |
| tensors must be on the same device | model、输入、目标是否同设备 |
| loss 不下降 | 配对、学习率、zero_grad、噪声和目标规律 |
| loss 出现 NaN | 数据有限性、学习率是否过大 |
| 只看到了前几条数据 | 是否每次都 next(iter(loader)) |
| 测试效果异常好 | 数据重复、轨迹泄漏、误用全部数据 |
| Windows worker 启动报错 | num_workers=0、主入口保护 |
| 修改 batch 后收敛速度差异大 | 更新次数和学习率是否一起考虑 |
| 后期 loss 不严格单调 | mini-batch 噪声、固定学习率、标签噪声 |

不要一遇到 loss 波动就增加模型层数。先确认数据接口正确，再讨论优化策略。

## 27. 与后续世界模型学习的联系

这里学习的是：

```text
f_theta(x, y, action) -> (next_x, next_y)
```

也就是一个最小的单步动力学模型。它是监督学习形式：每条样本提供当前状态、动作和下一状态。

但这还不是完整的 TD-MPC 或强化学习算法：

- 没有 reward、value、policy 或规划；
- 没有 replay buffer 的在线更新；
- 没有多步 rollout 误差；
- 没有潜在状态编码器。

当前阶段先把“transition 如何被取出并送入训练”学牢。以后把输入换成更高维状态、图像或潜在表示时，batch、shuffle、Dataset/DataLoader 和评估隔离这些原则仍然适用。

## 28. 四道通关题的完整口述版本

**为什么不把所有数据一次作为一个 batch？**

可以这样做，但数据和中间激活可能超出内存；而且同样 epoch 下全量 batch 只有一次更新，小批量能在有限内存下更频繁地优化。小数据的全量 batch 是合法且有时合理的策略。

**batch_size 是什么？**

是一个 batch 里包含的样本数量。在本例中通常一次用这些样本完成前向、计算平均 MSE、反向和一次更新；最后一批可能更小。它不是输入特征维度，也不是 epoch 数。

**为什么训练集通常需要 shuffle=True？**

为减少原始排序造成的局部相关性，让一批数据更接近总体分布；它会打乱样本顺序但保留输入和标签配对。需要时间顺序的任务要另行设计，不能机械打乱。

**为什么测试集不能参与参数更新？**

测试集用于估计对未参与训练数据的泛化能力。用它更新参数，或根据它反复选择超参数，会污染这个评估。测试阶段固定模型，eval 加 no_grad，不调用 optimizer。

补充：对固定模型和本例的整体平均 MSE，测试集即使 shuffle=True 通常也不会改变数学上的平均值，最多有细微浮点求和差异。测试集通常设 False 是为了顺序稳定、便于复查和匹配预测，不是因为 shuffle 本身会训练参数。

## 29. 官方资料阅读建议

先读你提供的教程：

[Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

对照时关注：

1. 自定义 Dataset 的 __init__、__len__、__getitem__。
2. DataLoader 的 batch_size 与 shuffle。
3. 用 iter/next 或 for 读取一批。
4. 图像分类的“图片/类别”如何对应本例的“状态动作/下一状态”。

深入查参数时再看：

- [torch.utils.data API](https://docs.pytorch.org/docs/stable/data.html)
- [random_split](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.random_split)
- [MSELoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html)
- [no_grad](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html)

你不需要在今天记住 distributed sampler、prefetch_factor 或持久 worker。先能从零写出 Dataset，并解释一个 batch 怎样触发一次训练更新，即达到本阶段核心目标。

