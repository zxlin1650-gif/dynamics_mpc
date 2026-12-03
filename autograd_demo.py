import torch

#1 The simplest one-layer neural network, with input x, parameters w and b, and some loss function.
x = torch.ones(5)  # input tensor   输入特征
y = torch.zeros(3)  # expected output  真实标签
w = torch.randn(5, 3, requires_grad=True)   #requires_grad=True 表示 w 是模型参数，PyTorch 会追踪与它相关的计算，并在反向传播时计算梯度
b = torch.randn(3, requires_grad=True)      #w、b 是待训练参数
z = torch.matmul(x, w)+b    #z = x @ w + b 是一个线性层。z 通常称为 logits，也就是还没有经过 sigmoid 的原始预测值
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)   #计算二元交叉熵损失，但输入是 logits z，而不是概率。相当于先做sigmoid再做BCE，binary_cross_entropy_with_logits 内部做了数值稳定处理，比“先 sigmoid 再 BCE”更稳定。binary_cross_entropy_with_logits 的输入应当是 logits
#二元交叉熵损失衡量“预测为正类的概率”与“真实 0/1 标签”之间的差异；预测越接近真实标签，损失越小；模型越自信却答错，惩罚越重

#2 grad_fn 记录产生该张量的最后一个运算
print(f"Gradient function for z = {z.grad_fn}")        
print(f"Gradient function for loss = {loss.grad_fn}")

#3 Computing Gradients
loss.backward()  #To compute derivatives    #essentially equivalent to calling backward(torch.tensor(1.0))
print(w.grad)    #retrieve the values from w.grad and b.grad
print(b.grad)
#We can only obtain the grad properties for the leaf nodes of the computational graph, which have requires_grad property set to True.
#We can only perform gradient calculations using backward once on a given graph
#If we need to do several backward calls on the same graph, we need to pass retain_graph=True to the backward call

#4 Disabling Gradient Tracking
z = torch.matmul(x, w)+b   
print(z.requires_grad)    #By default, all tensors with requires_grad=True are tracking their computational history and support gradient computation.

with torch.no_grad():   #There are some cases when we do not need to do that, for example, when we only want to do forward computations through the network.
    z = torch.matmul(x, w)+b
print(z.requires_grad)

z = torch.matmul(x, w)+b
z_det = z.detach()         #Another way to achieve the same result is to use the detach() method on the tensor
print(z_det.requires_grad)
#There are reasons you might want to disable gradient tracking:
##To mark some parameters in your neural network as frozen parameters.
##To speed up computations when you are only doing forward pass, because computations on tensors that do not track gradients would be more efficient.

#5 Tensor Gradients and Jacobian Products
#There are cases when the output function is an arbitrary tensor. In this case, PyTorch allows you to compute so-called Jacobian product, and not the actual gradient.
inp = torch.eye(4, 5, requires_grad=True)
out = (inp+1).pow(2).t()      #inp + 1 表示把标量 1 加到 inp 的每一个元素上。这叫广播（broadcasting）：标量 1 会被“扩展”成和 inp 同形状的全 1 张量，然后逐元素相加。inp + 1 会新建一个张量，inp 本身不变。.pow(2)表示幂
out.backward(torch.ones_like(out), retain_graph=True)   #Jacobian Product is achieved by calling backward with v as an argument. The size of v should be the same as the size of the original tensor
print(f"First call\n{inp.grad}")
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nSecond call\n{inp.grad}")     #PyTorch 的默认行为是：梯度会累加，而不是覆盖。所以第二次反向传播得到的梯度会加到第一次的梯度上
inp.grad.zero_()  #把 inp.grad 原地清零
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nCall after zeroing gradients\n{inp.grad}")
#When doing backward propagation, PyTorch accumulates the gradients, i.e. the value of computed gradients is added to the grad property of all leaf nodes of computational graph. If you want to compute the proper gradients, you need to zero out the grad property before. In real-life training an optimizer helps us to do this.when doing backward propagation, PyTorch accumulates the gradients, i.e. the value of computed gradients is added to the grad property of all leaf nodes of computational graph. If you want to compute the proper gradients, you need to zero out the grad property before. In real-life training an optimizer helps us to do this.

