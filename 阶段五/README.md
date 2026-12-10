# 第五阶段：从已有二维仿真环境生成训练数据

本项目对应第 7～8 天：把真实环境的单步转移变成监督学习数据，并接入上一阶段的 Dataset / DataLoader。

**核心问题：已知当前位置和动作，预测下一步位置。**

```text
原始样本：[2, 3, RIGHT] -> [3, 3]
动作编号：[2, 3, 4]     -> [3, 3]
7×7 归一化：[2/6, 3/6, 4] -> [3/6, 3/6]
```

默认已生成 **6000 条训练样本 + 1200 条测试样本**，可以先检查现有数据，不必重新生成。

## 1. 文件与阅读顺序

```text
learned_dynamics_mpc/
├── environment.py       # 从原项目提取的真实运动规则
├── data.py              # 采集、归一化、保存、校验、统计
├── dataset.py           # 将 NPZ 包装成 PyTorch Dataset
├── inspect_data.py      # 读盘，校验每条标签与数据指纹
├── dataloader_demo.py   # 单样本和 batch 演示
├── test_environment.py  # 方向与边界测试
├── test_data.py         # 标签、复现、保存、DataLoader 测试
├── requirements.txt
├── datasets/default/
│   ├── train.npz        # 训练原始数组 + float32 归一化数组
│   ├── test.npz
│   ├── train.csv        # 方便人工阅读，同一批训练样本
│   ├── test.csv
│   ├── config.json      # 环境、样本数、随机种子、动作编码等
│   └── summary.json     # 动作分布、覆盖率、重复与重叠统计
├── README.md            # 运行入口
├── 阶段5_学习笔记.md      # 详细原理、代码讲解、练习与答案
└── report.md            # 本次实际运行结果和学习报告模板
```

题目中列出的 `model.py`、`train_dynamics.py`、`evaluate_dynamics.py`、`rollout.py`、`planner.py`、`run_planning.py` 是后续阶段的扩展位置；本次完整实现数据阶段，不放空文件。笔记中提供了后续模型的最小接口。

## 2. 环境准备

建议 Python 3.10+；CPU 即可，不需要 GPU。

在终端进入此目录后运行，以下命令适用于 PowerShell、CMD，也适用于常见 Unix shell：

```bash
python --version
python -m pip install -r requirements.txt
```

如果先前已安装 NumPy 和 PyTorch，可以直接运行。需要特定 CUDA 版本时，按 PyTorch 官方安装选择器安装适合本机的 PyTorch。

## 3. 先运行已有数据

```bash
python environment.py
python inspect_data.py
python dataloader_demo.py
python -m unittest discover -v
```

预期关键输出：

```text
RIGHT: (3, 3)
RIGHT at edge: (6, 3)
train: (6000, 3) -> (6000, 2)
test:  (1200, 3) -> (1200, 2)
One input shape:  (3,)
One target shape: (2,)
Batch shapes: (64, 3) (64, 2)
One full train epoch: 94 batches, 6000 samples
Test batches: 19
```

输出的具体文字可能不同，以脚本实际输出为准。`inspect_data.py` 会对全部 7200 行重放环境转移。

## 4. 重新生成

默认目录已经存在，因此重新生成时选择新目录：

```bash
python data.py --output datasets/my_run
python inspect_data.py --data-dir datasets/my_run
python dataloader_demo.py --data-dir datasets/my_run
```

自定义样本数、种子、网格与轨迹长度：

```bash
python data.py --width 9 --height 5 --train-samples 8000 --test-samples 1500 --seed 123 --episode-length 40 --output datasets/rectangular
```

对照独立状态采样：

```bash
python data.py --sampling independent --output datasets/independent
```

检查种子复现：

```bash
python data.py --seed 42 --output datasets/reproduce
```

比较 `datasets/default/config.json` 与新目录配置中的 `array_fingerprints`：相同代码、参数和软件环境下应相同。配置记录 NumPy/Python 版本和生成代码 SHA-256；复现实验时也需要保留对应代码。不要用 NPZ 压缩文件整体的哈希代替数组内容比较。

`--output` 指定的目录若已存在，程序会拒绝覆盖；相对路径以当前终端目录为基准。不传 `--output` 时，默认使用脚本旁的 `datasets/default`。

## 5. 环境规则

| 编号 | 动作 | 位移 |
|---|---|---|
| 0 | STAY | (0, 0) |
| 1 | UP | (0, +1) |
| 2 | DOWN | (0, -1) |
| 3 | LEFT | (-1, 0) |
| 4 | RIGHT | (+1, 0) |

坐标原点在左下。`x ∈ {0,...,width-1}`，`y ∈ {0,...,height-1}`。越界动作裁剪到边界，仍保存为合法训练样本。本次没有障碍物、速度或噪声。

`environment.py` 保留了 `../python_only_project/main.py` 的位置更新规则；数据阶段去掉了奖励、目标和到达目标终止条件，由采集器每 50 步随机重置起点。原项目字符串动作列表的顺序与这里的数字编码不同，不能直接把旧列表索引当作新编号。

## 6. 保存数组的契约

| 键 | 形状 | dtype | 意义 |
|---|---|---|---|
| states | [N, 2] | int64 | 原始当前位置 |
| actions | [N, 1] | int64 | 离散动作编号 |
| next_states | [N, 2] | int64 | 原始下一步位置 |
| inputs | [N, 3] | float32 | 归一化 x、y + 原动作编号 |
| targets | [N, 2] | float32 | 归一化下一步坐标 |
| episode_ids | [N] | int64 | 所在 split 内的轨迹编号 |
| step_ids | [N] | int64 | 轨迹内步号，从 0 开始 |

NPZ 是供程序读取的数组文件，CSV 是同一份数据的可读副本；二者不是两套额外样本。PyTorch 接收的输入和回归标签均为 float32。动作列参与普通 MLP 拼接时转为浮点数，不会改变它的类别语义。

## 7. 阶段验收

- 能从 `(state, action, next_state)` 解释一条样本。
- 能说清输入、标签以及模型预测的物理含义。
- 能手算边界转移和非方形网格归一化。
- 能解释 `[3] / [2]` 与 `[B, 3] / [B, 2]`。
- 能重跑生成配置，验证数组内容相同。
- 能解释独立采集的测试轨迹为什么仍可能包含训练中出现过的 `(state, action)`。
- 能独立运行数据检查和测试，不需要先训练网络。

下一阶段再用训练集训练 `f_theta(state, action) -> next_state`。本阶段没有执行模型训练，也不产生模型准确率或规划成功率。
