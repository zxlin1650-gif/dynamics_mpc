import torch

# The simplest one-layer neural network, with input x, parameters w and b, and some loss function.
x = torch.ones(5)  # input tensor   输入特征
y = torch.zeros(3)  # expected output  真实标签
w = torch.randn(5, 3, requires_grad=True)   #requires_grad=True 表示 w 是模型参数，PyTorch 会追踪与它相关的计算，并在反向传播时计算梯度
b = torch.randn(3, requires_grad=True)      #w、b 是待训练参数
z = torch.matmul(x, w)+b    #z = x @ w + b 是一个线性层。z 通常称为 logits，也就是还没有经过 sigmoid 的原始预测值
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)   #计算二元交叉熵损失，但输入是 logits z，而不是概率。相当于先做sigmoid再做BCE，binary_cross_entropy_with_logits 内部做了数值稳定处理，比“先 sigmoid 再 BCE”更稳定。binary_cross_entropy_with_logits 的输入应当是 logits
#二元交叉熵损失衡量“预测为正类的概率”与“真实 0/1 标签”之间的差异；预测越接近真实标签，损失越小；模型越自信却答错，惩罚越重

print(f"Gradient function for z = {z.grad_fn}")
print(f"Gradient function for loss = {loss.grad_fn}")

loss.backward()
print(w.grad)
print(b.grad)

z = torch.matmul(x, w)+b
print(z.requires_grad)

with torch.no_grad():
    z = torch.matmul(x, w)+b
print(z.requires_grad)

z = torch.matmul(x, w)+b
z_det = z.detach()
print(z_det.requires_grad)

inp = torch.eye(4, 5, requires_grad=True)
out = (inp+1).pow(2).t()
out.backward(torch.ones_like(out), retain_graph=True)
print(f"First call\n{inp.grad}")
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nSecond call\n{inp.grad}")
inp.grad.zero_()
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nCall after zeroing gradients\n{inp.grad}")

