import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor


# =========================
# 1. 选择运行设备
# =========================

if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("使用设备：", device)


# =========================
# 2. 下载并加载数据
# =========================

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)

batch_size = 64

train_dataloader = DataLoader(
    training_data,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,  # Windows 下建议使用 0
)

test_dataloader = DataLoader(
    test_data,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
)


# =========================
# 3. 定义神经网络
# =========================

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


model = NeuralNetwork().to(device)

print(model)


# =========================
# 4. 定义损失函数和优化器
# =========================

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=1e-3,
)


# =========================
# 5. 定义训练函数
# =========================

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)

    model.train()

    for batch, (X, y) in enumerate(dataloader):
        X = X.to(device)
        y = y.to(device)

        # 前向传播
        pred = model(X)

        # 计算损失
        loss = loss_fn(pred, y)

        # 反向传播
        loss.backward()

        # 更新模型参数
        optimizer.step()

        # 清空梯度
        optimizer.zero_grad()

        if batch % 100 == 0:
            current = batch * len(X)

            print(
                f"loss: {loss.item():>7f}  "
                f"[{current:>5d}/{size:>5d}]"
            )


# =========================
# 6. 定义测试函数
# =========================

def test_loop(dataloader, model, loss_fn):
    model.eval()

    size = len(dataloader.dataset)
    num_batches = len(dataloader)

    test_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            pred = model(X)

            test_loss += loss_fn(pred, y).item()
            correct += (
                (pred.argmax(1) == y)
                .type(torch.float)
                .sum()
                .item()
            )

    test_loss /= num_batches
    accuracy = correct / size

    print(
        f"测试结果："
        f"准确率: {100 * accuracy:>0.1f}%, "
        f"平均损失: {test_loss:>8f}"
    )


# =========================
# 7. 开始训练
# =========================

epochs = 5

for epoch in range(epochs):
    print(f"\n第 {epoch + 1}/{epochs} 轮训练")

    train_loop(
        train_dataloader,
        model,
        loss_fn,
        optimizer,
    )

    test_loop(
        test_dataloader,
        model,
        loss_fn,
    )

print("\n训练完成！")


# =========================
# 8. 查看一批预测结果
# =========================

classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

model.eval()

X, y = next(iter(test_dataloader))

with torch.no_grad():
    X = X.to(device)
    pred = model(X)
    predicted_classes = pred.argmax(1).cpu()

print("\n前 10 张图片的预测结果：")

for i in range(10):
    predicted = classes[predicted_classes[i]]
    actual = classes[y[i]]

    print(
        f"第 {i + 1} 张："
        f"预测={predicted:<12} "
        f"真实={actual}"
    )