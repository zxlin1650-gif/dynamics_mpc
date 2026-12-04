# 第三阶段：使用 MLP 完成 sin(x) 小型回归项目

## 1. 本阶段到底在学习什么

给定一个实数 x，让模型输出一个实数 ŷ，尽可能接近 sin(x)。这是回归任务：预测连续数值，不是分类。x 的单位是弧度，不是角度；π 弧度等于 180°。

```text
输入 x → MLP → 预测 ŷ
                  ↓ 与真实 y = sin(x) 比较
                 MSE → backward → Adam 更新参数
```

我们的数据由 sin 生成，但 `forward()` 中绝不能直接返回 sin(x)：训练时模型只能通过输入、目标和误差调整参数。训练结束后，模型实现的是一个近似函数 fθ(x)，θ 表示所有权重和偏置。

本任务限定训练范围为 [-π, π]。在这个范围内拟合成功，不等于学到了正弦函数的全局周期规律。

## 2. 文件与建议阅读顺序

| 文件 | 内容 | 阅读顺序 |
| --- | --- | --- |
| `model.py` | 网络定义、形状检查、未训练模型演示 | 先看 |
| `train.py` | 数据、训练、验证、保存、加载、独立预测、绘图 | 再看 |
| 本笔记 | 概念解释、完整运行步骤、故障排查、自测 | 对照看 |

运行后还会产生以下结果文件，它们不是需要手写的源代码：

| 结果文件 | 内容 |
| --- | --- |
| `loss_history.json` | 所有 epoch 的训练和验证 MSE 列表 |
| `sine_mlp_checkpoint.pt` | 权重、结构超参数、优化器状态等 |
| `training_curves.png` | 训练和验证损失曲线，需加 `--plot` |
| `new_data_predictions.png` | 区间内真值与预测曲线，需加 `--plot` |

已验证的基线实验放在 `runs/baseline/`。每个实验建议指定不同 `--output-dir`；相同目录再次运行会覆盖同名结果。

## 3. 环境准备和第一遍运行

在本项目目录打开终端，使 `model.py` 和 `train.py` 位于同一个文件夹。先检查当前 Python：

```powershell
python -c "import sys, torch; print(sys.executable); print(torch.__version__)"
```

如果尚未安装，CPU 入门可安装：

```powershell
python -m pip install torch
python -m pip install matplotlib
```

`torch` 必需，`matplotlib` 只用于可选绘图。脚本自身不直接依赖 NumPy。CUDA 安装应根据显卡和系统选择 PyTorch 官网对应命令；本阶段不需要 GPU。脚本使用 `weights_only=True`，请使用支持该参数的现代 PyTorch 版本。

你这台机器已有可用解释器 `C:\Users\啊哈\AppData\Local\Programs\Python\Python312\python.exe`。如果 `python` 指向了其他环境，可在 PowerShell 中这样调用：

```powershell
& "C:\Users\啊哈\AppData\Local\Programs\Python\Python312\python.exe" model.py
& "C:\Users\啊哈\AppData\Local\Programs\Python\Python312\python.exe" train.py --plot --output-dir runs/my_first_run
```

正常使用已激活的 PyTorch 环境时，按以下顺序：

```powershell
# 1. 检查模型结构和输入输出形状；此时还没有训练
python model.py

# 2. 快速试跑，确认训练能执行
python train.py --epochs 20 --output-dir runs/smoke

# 3. 完整训练，默认 500 个 epoch，使用 CPU
python train.py --epochs 500 --plot --output-dir runs/my_first_run

# 4. 在新的 Python 进程中加载已有模型，不重新训练
python train.py --predict-only --checkpoint runs/my_first_run/sine_mlp_checkpoint.pt --x -2.5 -0.5 0 0.5 2.5
```

默认不指定输出目录时，文件写到 `train.py` 所在目录。指定相对路径 `runs/exp1` 时，路径相对于终端当前目录。因此建议先进入项目目录再运行。`--checkpoint` 用于独立预测；训练时保存位置由 `--output-dir` 决定。

`--device cpu` 是默认设置；`--device auto` 会在 CUDA 可用时选 CUDA。这个小网络通常不需要 GPU。代码用 `torch.set_num_threads(1)` 减少微型矩阵计算的线程调度开销，这不是所有大模型的最佳设置。

## 4. 两天的学习安排

### 第 4 天：从模型到训练

1. 阅读 `model.py`，独立画出 1 → 64 → 64 → 1 的结构。
2. 运行形状演示，解释输入为什么是 `[3, 1]`，输出为什么也是 `[3, 1]`。
3. 阅读 `make_datasets()`，确认样本数、区间和数据划分。
4. 对照 `train_one_epoch()` 手写一次前向、损失、清零、反向和更新。
5. 跑 20 个 epoch，再跑 500 个 epoch；观察损失变化。

### 第 5 天：从训练到完整项目

1. 阅读 `evaluate()`，解释为什么既用 eval 又用 no_grad。
2. 打开损失 JSON 和两张图，理解误差而不只看脚本是否报错。
3. 阅读保存和加载函数，使用独立预测命令。
4. 改变隐藏层宽度或学习率，保存到新实验目录，比较结果。
5. 合上笔记回答最后的五道通关题，并尝试从空文件重写核心训练循环。

## 5. 张量形状：这个项目最重要的约定

每个样本只有一个输入 x、一个目标 sin(x)。但我们一次处理多个样本，因此保留批次维和特征维：

```python
x = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float32)
y = torch.sin(x)
# x.shape == [3, 1]
# y.shape == [3, 1]
```

| 位置 | 一般形状 | 当 B=32、H=64 时 |
| --- | --- | --- |
| 输入 | `[B, 1]` | `[32, 1]` |
| 第一层 Linear 后 | `[B, H]` | `[32, 64]` |
| 第一层 ReLU 后 | `[B, H]` | `[32, 64]` |
| 第二层 Linear、ReLU 后 | `[B, H]` | `[32, 64]` |
| 输出层后 | `[B, 1]` | `[32, 1]` |
| MSELoss 后 | `[]`（标量） | 一个数 |

B 是批次中的样本数，H 是隐藏层特征数。64 不是 batch size，也不是预测 64 个答案。每个样本先被映射到 64 维隐藏表示，再压缩成一个预测值。

最后一批不一定有 32 个样本。本项目训练集有 420 个样本，batch size 为 32 时，一轮有 14 批：13 批各 32 个，最后一批 4 个。模型支持不同 B。

### 从列表变成模型输入

```python
x_values = [-1.0, 0.0, 1.0]
x = torch.tensor(x_values, dtype=torch.float32).reshape(-1, 1)
# -1 表示由元素总数自动推算这一维，结果是 [3, 1]

x_single = torch.tensor([[0.5]], dtype=torch.float32)
# 单个样本也保留批次维：[1, 1]
```

不要让预测为 `[B,1]`、目标为 `[B]` 后直接计算 MSE；广播可能把计算扩展成 `[B,B]`，比较了错误的样本配对。这里预测和目标都必须是 `[B,1]`。

模型参数默认是 float32，输入也使用 float32；从其他工具导入 float64 数据时应转换。输入和模型还必须位于同一设备。

## 6. 读懂 `class MyModel(nn.Module)`

### 6.1 为什么继承 nn.Module

`nn.Module` 是 PyTorch 网络模块基类，提供参数和子模块注册、`parameters()`、`state_dict()`、设备迁移和模式切换等功能。

```python
class MyModel(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(1, hidden_dim)
```

`super().__init__()` 先初始化父类内部机制，随后把 Linear 赋给 `self.fc1`，PyTorch 就能追踪它的参数。不要在 `forward()` 中新建 Linear：那会在每次预测时创建新随机参数，破坏学习。

### 6.2 `__init__()` 与 `forward()`

`__init__()` 通常在实例化模型时执行一次，创建结构和初始参数。`forward()` 在每次 `model(x)` 时执行，用当前参数处理本批数据。

```python
model = MyModel(hidden_dim=64)   # 创建一套参数
y_pred = model(x)              # 使用这套参数
```

通常调用 `model(x)`，让 Module 的调用机制处理 forward 和钩子等逻辑，不直接把 `model.forward(x)` 当作惯用写法。

### 6.3 Linear 到底算什么

数学写成 h = Wx + b；批量张量中采用 `x @ weight.T + bias`。

| 层 | weight 形状 | bias 形状 | 参数个数 |
| --- | --- | --- | --- |
| Linear(1,64) | `[64,1]` | `[64]` | 128 |
| Linear(64,64) | `[64,64]` | `[64]` | 4160 |
| Linear(64,1) | `[1,64]` | `[1]` | 65 |
| 合计 | — | — | 4353 |

权重和偏置默认 `requires_grad=True`，无需手动为每个参数设置。输入 x 不需要 `requires_grad=True`：训练需要的是损失对参数的梯度，而不是对输入的梯度。

### 6.4 为什么需要 ReLU

ReLU(z)=max(0,z)。它不改变形状，没有可训练参数，但引入非线性。多层纯 Linear 的组合仍然只是一个仿射变换，无法在整个 [-π,π] 上拟合弯曲的正弦曲线。ReLU MLP 在一维输入下表示分段线性函数，可以用多段直线逼近平滑曲线。

最后一层后不加 ReLU：sin(x) 有负值，输出必须允许为负。也不使用分类任务的 softmax。当前输出没有硬限制在 [-1,1]，即使真值在这个范围，预测仍可能稍微超出。

## 7. 数据生成、划分与 DataLoader

```python
x = torch.linspace(-torch.pi, torch.pi, 600, dtype=torch.float32).reshape(-1, 1)
y = torch.sin(x)
```

这生成包含端点的 600 个等距 x。随后随机打乱索引并切分：训练 420 个、验证 90 个、测试 90 个。三部分索引互不重叠，合起来覆盖所有样本。

| 数据集 | 用途 | 能否更新参数 | 何时使用 |
| --- | --- | --- | --- |
| 训练集 | 拟合模型参数 | 可以 | 每个 epoch |
| 验证集 | 监控效果、辅助选择超参数 | 不可以 | 每个 epoch 后 |
| 测试集 | 最后报告模型效果 | 不可以 | 完成训练并加载后 |

本项目刻意随机划分，让各部分通常都覆盖同一个区间，考察区间内的插值能力。它不是时间序列任务；真正的时间序列预测往往需要按时间划分，不能照搬随机切分。

验证集可以用来调学习率或 epoch 数，但反复根据测试成绩改模型会让测试集失去独立评估意义。因为本题无噪声且低维，成绩好只表明这个简单任务拟合得好，不代表真实复杂任务同样容易。

```python
dataset = TensorDataset(x_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

`TensorDataset` 保持输入目标配对；`DataLoader` 负责分批。训练时打乱有助于避免每次都按位置顺序更新；验证和测试不打乱，便于稳定检查。脚本使用默认 `num_workers=0`，方便在 Windows 上直接运行。

epoch 是遍历一次完整训练集；batch 是一次处理的一组样本；step 是一次参数更新。默认 500 轮、每轮 14 批，总计 7000 次 Adam 更新。

`set_seed(42)` 固定 Python 和 PyTorch 随机种子；划分另外使用独立的 `torch.Generator`，让数据划分更明确。固定种子有助于复现，但不能保证不同版本、设备或某些 CUDA 算法逐位一致。

## 8. MSE 损失与 Adam 优化器

```python
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

对于本题的 B 个标量输出：

```text
MSE = ((ŷ₁-y₁)² + ... + (ŷB-yB)²) / B
```

例如预测 `[0.4,-0.2]`、目标 `[0.5,0.0]`，MSE = (0.01+0.04)/2 = 0.025。默认 `reduction='mean'` 返回一个标量；误差平方使正负误差不会相互抵消，并对大误差施加更大惩罚。

MSE 不是分类准确率，也不是平均绝对误差。RMSE=√MSE 与 y 具有相同单位，但仍不是每个点的误差上限。

Adam 维护梯度一阶和二阶矩的移动统计，对各参数调整更新幅度。本阶段理解“它读取参数梯度、维护自己的状态、更新参数”即可，不必先推导全部公式。学习率 `1e-3=0.001` 控制总体更新尺度，不能机械理解为所有参数都减去同样大小。

模型与优化器在 epoch 循环外创建，避免每轮重新初始化权重或丢掉 Adam 历史。先把模型移到设备，再把它的参数交给优化器。

## 9. 一次训练更新的完整解释

```python
model.train()
for x_batch, y_batch in train_loader:
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)

    predictions = model(x_batch)
    loss = loss_function(predictions, y_batch)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

1. **forward**：使用当前参数计算预测，并记录需要求导的运算关系。
2. **loss**：把预测与目标压缩成一个标量误差。
3. **zero_grad**：清除之前残留的参数梯度。
4. **backward**：通过链式法则计算损失对各参数的偏导，写入 `.grad`。
5. **step**：Adam 根据梯度及历史状态修改权重和偏置。

`backward()` 计算梯度，本身不负责优化器更新；`step()` 使用已有梯度，本身不代替反向传播。少了 backward，优化器通常没有可用梯度；少了 step，参数不会被这段代码更新。

PyTorch 默认累加梯度，所以普通每批更新需要每批清零。清零也可以放在 forward 之前；关键是必须在本轮 backward 之前，不能在 backward 和 step 中间清掉刚计算的梯度。

每个批次重新 forward，形成新的计算图。正常训练不需要 `retain_graph=True`。`loss.item()` 将单元素张量取成 Python 数字，仅用于日志；不要写 `loss.item().backward()`，Python 数字不再带有计算图。

### 为什么输入不求导也能训练

模型中的 weight、bias 需要梯度，即使数据 x 不需要梯度，涉及参数的前向运算仍会被 autograd 记录。我们优化 θ 使 L(fθ(x),y) 下降，而不是修改 x 本身。

## 10. 怎样正确记录训练损失和验证损失

`history['train_loss']` 和 `history['validation_loss']` 各保存每轮一个 Python 浮点数，JSON 的索引 0 对应 epoch 1。默认 500 轮，各列表长度为 500。终端只间隔打印，但文件记录每一轮。

### 为什么按样本数加权

```python
total_loss += loss.item() * batch_size
total_examples += batch_size
average_loss = total_loss / total_examples
```

MSELoss 已经是当前批次的均值。乘以该批样本数后累加，再除以总样本数，才能让每个样本权重一致。例如最后一批只有 4 个样本，不能让它和 32 个样本的整批拥有相同权重。本题每个样本只有一个输出，这个统计就是所有样本的平均 MSE。

### 两个损失不完全处于同一测量条件

训练损失累计的是训练过程中各批次、各个参数状态下的误差。每批之后都更新参数，所以这一轮内模型一直在变化。验证损失在一轮结束后，用同一份固定参数计算。再加上两者样本不同，验证损失偶尔低于训练损失完全正常，不能直接认定数据泄漏或计算出错。

若想严格对比同一个参数状态，可以在一轮结束后额外 `evaluate(model, train_loader, ...)`，但这与现有 `train_loss` 的定义不同。

### 如何读损失曲线

- 两者整体下降：模型通常在学习。
- 两者长期很高：检查网络能力、学习率、数据形状和训练步骤。
- 训练持续改善、验证长期恶化：可能过拟合，但应结合样本量和随机波动判断。
- 短期尖峰：可能来自随机批次、学习率和优化过程，不等于一定过拟合。
- NaN 或无穷：检查数据和学习率，不能把它当作训练完成。

本例没有早停，也没有选择最优验证轮。保存的是**最后一轮**参数，便于初学者跟踪完整流程。最后一轮不一定是验证误差最小的一轮，这是本教学脚本有意保留的简化。

读取历史：

```python
import json
from pathlib import Path

history = json.loads(Path('runs/baseline/loss_history.json').read_text(encoding='utf-8'))
validation = history['validation_loss']
best_index = min(range(len(validation)), key=validation.__getitem__)
print('最小验证损失对应 epoch:', best_index + 1)
print('最小验证损失:', validation[best_index])
print('最后一轮验证损失:', validation[-1])
```

仅知道最优 epoch 并不能恢复那一轮权重。若扩展为保存最佳模型，应在验证改善的当时保存 `state_dict`。不要只写 `best_weights = model.state_dict()` 然后一直训练，因为它包含对参数张量的引用；需要立即保存或对内存快照深拷贝。

## 11. `train()`、`eval()` 与 `no_grad()` 的准确区别

| 调用 | 作用 | 会更新参数吗 | 会自动关闭梯度吗 |
| --- | --- | --- | --- |
| `model.train()` | 设置模块为训练模式 | 不会 | 不会 |
| `model.eval()` | 设置模块为评估模式 | 不会 | 不会 |
| `torch.no_grad()` | 让上下文内普通前向运算不记录梯度图 | 不会 | 暂时禁用梯度记录 |
| `loss.backward()` | 计算并累加参数梯度 | 不会 | 不适用 |
| `optimizer.step()` | 使用梯度更新参数 | 会 | 不替代评估上下文 |

### 评估为什么要 eval

Dropout 在训练中随机屏蔽部分激活，评估时停止这种随机屏蔽；BatchNorm 在默认跟踪统计的配置下，训练时使用批统计并更新运行统计，评估时使用已有运行统计。`eval()` 会递归切换子模块模式。

当前网络只包含 Linear 和 ReLU，它们没有这种模式差异，所以在同样参数和输入下，单独切换 train/eval 不会改变输出。仍然调用 eval，是为了让训练框架正确并适应以后更复杂的模型。

`eval()` 不会冻结参数的 `requires_grad`，也不会清空 `.grad`。验证结束后，下一轮开头调用 `model.train()`，避免把未来带 Dropout/BatchNorm 的网络一直留在评估模式。

### 测试为什么用 no_grad

测试只读取预测和损失，不需要损失对参数的梯度，禁用梯度图能减少内存和计算开销。它不改变训练/评估模式，所以要和 eval 配合：

```python
model.eval()
with torch.no_grad():
    predictions = model(x)
```

代码中的 `@torch.no_grad()` 是函数装饰器，使整个 evaluate 函数在这个上下文下执行。离开函数或上下文后，外部正常的梯度记录状态会恢复。它不会永久冻结模型。

别把训练 forward 包进 no_grad，否则损失通常不再连接到参数计算图，backward 无法按预期工作。特殊分析（例如求输入敏感度）可能在 eval 模式下仍需梯度，但本项目普通测试不需要。

## 12. 保存模型：保存的到底是什么

```python
checkpoint = {
    'epoch': epoch,
    'model_config': {'hidden_dim': model.fc1.out_features},
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'history': history,
    'seed': seed,
}
torch.save(checkpoint, path)
```

`state_dict()` 是参数名到张量的映射，当前模型的键包括：

```text
fc1.weight、fc1.bias
fc2.weight、fc2.bias
fc3.weight、fc3.bias
```

ReLU 没有参数，所以没有对应权重项。一般 Module 的 state_dict 还可能包含持久缓冲区，例如 BatchNorm 的运行统计。

这里没有直接 `torch.save(model, path)`，因为保存参数和必要配置更容易跨代码环境管理。权重本身不能完整说明网络的前向规则，因此加载仍然需要 `model.py` 中的类定义和正确结构。

`optimizer_state_dict` 保留 Adam 的动量统计等，推理不需要它；这是为了让你看到训练检查点和纯推理权重的区别。当前命令行没有自动断点续训模式。只记录 seed 也不等于保存了所有 RNG 当前状态，所以本检查点不承诺逐位精确续训。

`.pt` 是常见扩展名，不是特殊语法要求。对同一路径再次保存会覆盖原文件。

## 13. 加载模型：先建立结构，再恢复参数

```python
checkpoint = torch.load(path, map_location=device, weights_only=True)
model = MyModel(**checkpoint['model_config']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

逐步理解：

1. `torch.load()` 读取保存的数据，得到 Python 字典，不会自动变成模型。
2. `map_location=device` 决定张量加载到 CPU 还是 CUDA，支持把 GPU 保存的权重映射回 CPU。
3. `MyModel(...)` 用保存的隐藏维度创建相同结构。这里先产生的随机初始权重随后会被替换。
4. `load_state_dict()` 把保存的权重、偏置写回相应参数。默认严格匹配键和形状。
5. `model.eval()` 显式设置推理模式。模式本身不是靠 state_dict 自动恢复的。

`weights_only=True` 使用受限反序列化方式，支持本文件中的张量、数字、列表和字典；它不是“丢弃其他键、只保留权重”的开关。本脚本不需要切换成 False。

常见错误：隐藏层宽度与保存时不一致、层名称被改动、用错误文件或错误路径。应检查结构和路径，不要用 `strict=False` 随意掩盖不匹配。

脚本还会对固定输入比较保存前和加载后的输出：

```python
with torch.no_grad():
    torch.testing.assert_close(model(probe), loaded_model(probe))
```

这检查恢复结果在数值容差内一致；模型重新训练一次再得到相似损失，不算真正验证了加载。

### 最小的独立调用示例

在项目目录的 Python 交互环境中：

```python
from pathlib import Path
import torch
from train import load_checkpoint, predict_new_data

device = torch.device('cpu')
model, checkpoint = load_checkpoint(
    Path('runs/baseline/sine_mlp_checkpoint.pt'), device
)
result = predict_new_data(model, [0.0, 0.3, 1.2], device)
print(result)
```

`if __name__ == '__main__':` 使得导入这些函数时不会自动启动训练。这里只加载一次已有权重，然后反复预测即可。

## 14. 新数据预测、插值和外推

```python
x_new = torch.tensor(x_values, dtype=torch.float32, device=device).reshape(-1, 1)
model.eval()
with torch.no_grad():
    predictions = model(x_new)
return predictions.squeeze(1).cpu()
```

模型输出始终是 `[N,1]`；辅助预测函数为了显示方便，在最后把它转换成 CPU 上的 `[N]`。这是接口层的整理，不代表模型的输入/输出约定变了。`squeeze(1)` 只删除特征维，即使 N=1，也保留长度为 1 的批次维。

默认演示输入 `[-2.5,-0.5,0.5,2.5]` 不等于生成网格中的训练坐标，且位于训练范围内，可以观察新点上的插值效果。真值 sin(x) 只用于事后比较，不会送进预测模型。

尝试外推：

```powershell
python train.py --predict-only --checkpoint runs/baseline/sine_mlp_checkpoint.pt --x -6 -4 0 4 6
```

MLP 不自带周期性保证。有限 ReLU 网络在一维轴上是分段线性的，足够远处最终表现为线性段；不能期待它自然无限重复正弦周期。使用区间外点可以揭示模型学到的是训练范围内的近似。

不要把“同一分布的独立测试”与“远离训练分布的外推”混成一个分数。两者回答的问题不同。

## 15. 常见故障与诊断

| 现象 | 优先检查 |
| --- | --- |
| `No module named torch` | 当前 Python 与安装包的 Python 是否一致，使用 `python -m pip` |
| 找不到 model | 两个源码是否在同一个目录，是否从正确路径运行 train.py |
| 输入形状错误 | 输入是不是 `[B,1]`，有无忘记 reshape |
| MSE 出现广播警告 | 预测和目标是否都为 `[B,1]` |
| float/double 类型冲突 | 输入是否 `dtype=torch.float32` |
| CPU/CUDA 设备冲突 | 输入、目标、模型是否在同一 device |
| backward 报没有梯度函数 | forward 是否误用了 no_grad、detach 或 item |
| 损失不下降 | 是否漏掉 backward/step，是否每轮重建模型或优化器 |
| 所有负值都预测不好 | 是否误在输出层加入 ReLU |
| 加载时报 shape mismatch | hidden_dim、层名和保存时是否一致 |
| 找不到 checkpoint | 是否给了正确 `--checkpoint`，训练输出目录是什么 |
| 没有曲线图片 | 是否传 `--plot`，当前环境是否安装 matplotlib |

绘图是可选功能；没有 matplotlib 时训练和结果保存仍然完成。脚本没有加入日志服务、复杂配置框架等额外概念，目的是先掌握 PyTorch 本身。

## 16. 通关标准：五个问题的完整答案

### ① 模型输入形状是什么？

`[B,1]`。B 是一次传入的样本数，1 是每个样本的输入特征数量。比如 32 个 x 对应 `[32,1]`，单个 x 对应 `[1,1]`。输入为与模型同设备的 float32 张量。

### ② 模型输出形状是什么？

`[B,1]`。每个输入样本输出一个连续数值，作为 sin(x) 的估计。隐藏层宽度 64 不会把最终输出变成 64 个值。

### ③ 为什么训练时要调用 backward？

它根据当前前向建立的计算图，用链式法则求损失对参数的梯度，并写入各参数 `.grad`。优化器需要这些梯度决定更新。backward 计算梯度，step 更新参数，两者职责不同。

### ④ 为什么评估时要使用 model.eval？

它切换模块的行为模式，使 Dropout、默认配置下的 BatchNorm 等按评估规则运行。当前 Linear/ReLU 网络虽然没有模式差异，仍应使用规范的评估流程。eval 不会自动禁用梯度。

### ⑤ 为什么测试时不需要计算梯度？

本任务测试仅计算预测与误差，不优化参数，因此不需要构建用于 backward 的计算图。no_grad 可以减少开销；它与 eval 配合使用，但作用不同。

### 加分自测

- 420 个训练样本、batch size=32，一轮几次 step？答案：14 次。
- 本模型共有多少可训练参数？答案：4353 个。
- ReLU 会改变形状吗？不会；会逐元素改变数值。
- 最后一层为什么不接 ReLU？目标包含负数。
- eval 是否清空梯度？不会。
- 测试数据需要 `requires_grad=True` 吗？本任务不需要。
- checkpoint 是最佳验证轮吗？当前脚本是最后一轮。
- 预测函数返回 `[N]`，模型却输出 `[N,1]`，矛盾吗？不矛盾，辅助函数最后做了 squeeze(1)。

## 17. 练习：每次只改变一个因素

先保留基线，再为各实验设置新目录。例如：

```powershell
python train.py --hidden-dim 8 --plot --output-dir runs/width8
python train.py --hidden-dim 128 --plot --output-dir runs/width128
python train.py --learning-rate 0.01 --plot --output-dir runs/lr001
python train.py --learning-rate 0.0001 --plot --output-dir runs/lr00001
```

每次记录参数、最终训练 MSE、验证 MSE和曲线特点；测试集留到选定方案后再用于最终评价。本教学脚本每次训练都会打印测试值，进行正式比较时不要把它作为调参依据。

建议练习顺序：

1. 把隐藏维度改成 8、64、128，观察容量与拟合效果。
2. 改学习率，解释慢收敛和震荡的区别。
3. 在实验副本中同时去掉两个隐藏层 ReLU，观察纯 Linear 组合的局限。原网络输出层本来就没有 ReLU，不要把删掉输出 ReLU 当作练习。
4. 将两个隐藏 ReLU 都换成 Tanh，观察光滑激活函数的拟合表现。
5. 减少训练点数，理解插值难度和划分随机性。
6. 扩展训练区间为 [-2π,2π]，同时更新绘图范围与笔记中的实验说明。
7. 实现“验证改善时保存最佳模型”，训练结束加载最佳权重再进行一次测试。
8. 脱离参考，手写 MyModel 和一轮训练，逐行解释。

不要一次改网络、学习率、采样方式和 epoch，否则难以解释结果变化来自哪里。

## 18. 官方参考与阅读重点

- [构建神经网络](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)：关注 nn.Module、__init__、forward、Sequential，以及各层的输入输出。
- [保存和加载模型](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)：关注 state_dict、torch.save、torch.load、load_state_dict 和加载后 eval。

官方示例可能是分类网络，请把其中的输入维度、输出维度和损失函数映射到本项目的标量回归问题，避免直接照搬分类输出层。

## 19. 本次实际运行记录（2026-12-08）

本节是交付前实际执行结果，不是预先编造的预期输出。环境为 Python 3.12、PyTorch 2.15.0+cpu；使用 CPU、seed=42、隐藏宽度 64、batch size=32、学习率 0.001、500 个 epoch。基线结果位于 `runs/baseline/`。

| 指标 | 实测值 |
| --- | --- |
| 训练 / 验证 / 测试样本数 | 420 / 90 / 90 |
| 第 1 轮训练 MSE | 0.393817 |
| 第 1 轮验证 MSE | 0.198626 |
| 最后一轮训练 MSE | 0.0000057514 |
| 最后一轮验证 MSE | 0.0000079337 |
| 加载后独立测试 MSE | 约 0.00000812 |
| 测试 RMSE | 约 0.00285 |
| 保存前后预测一致性 | 通过 |

新输入的预测结果：

| x（弧度） | 模型预测 | sin(x) | 绝对误差 |
| --- | --- | --- | --- |
| -2.5 | -0.593966 | -0.598472 | 0.004506 |
| -0.5 | -0.481245 | -0.479426 | 0.001819 |
| 0.5 | 0.480579 | 0.479426 | 0.001154 |
| 2.5 | 0.598084 | 0.598472 | 0.000388 |

复核项目包括：模型输入输出形状和参数量、三份数据无重叠且覆盖全部 600 个样本、500 轮损失完整且有限、JSON 与检查点中的历史一致、保存前后输出一致、独立 Python 进程加载并预测、单样本预测保留长度为 1 的输出、预测不记录梯度、两张曲线生成正常。

![训练和验证损失](runs/baseline/training_curves.png)

损失图的纵轴使用对数尺度，便于看清 1e-5 等小误差。每下降一格代表按数量级变化，不是固定减去相同数值。真实训练在第 200、350 轮附近等位置会有波动；不能预期每轮严格单调下降。

![真实函数与模型预测](runs/baseline/new_data_predictions.png)

预测曲线与真值基本重合，但不代表每个点误差都是零；表格更适合观察具体数值。图中的密集曲线只用于展示，不替代独立测试集的指标。不同版本或设备的数值可以略有差异，无需把每一位小数对齐才算成功。
