import torch
import numpy as np

print("PyTorch version:", torch.__version__)
print("Tensor:", torch.tensor([1, 2, 3]))
print("CUDA available:", torch.cuda.is_available())


### Initializing a Tensor
#Tensors can be created directly from data. The data type is automatically inferred.
data = [[1, 2],[3, 4]]
x_data = torch.tensor(data)
print(f"Tensor from data: \n {x_data} \n")

#Tensors can be created from NumPy arrays (and vice versa)
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
print(f"Tensor from a Numpy array: \n {x_np} \n")

#Tensors can be created from another tensor.The new tensor retains the properties (shape, datatype) of the argument tensor, unless explicitly overridden.
x_ones = torch.ones_like(x_data) # retains the properties of x_data
print(f"Tensor from another Tensor: Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float) # overrides the datatype of x_data
print(f"Tensor from another Tensor: Random Tensor: \n {x_rand} \n")

# With random or constant values:shape is a tuple of tensor dimensions. In the functions below, it determines the dimensionality of the output tensor.
shape = (2,3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)

print(f"Random Tensor: \n {rand_tensor} \n")
print(f"Ones Tensor: \n {ones_tensor} \n")
print(f"Zeros Tensor: \n {zeros_tensor}")


### Attributes of a Tensor: shape datatype device(stored on)
tensor = torch.rand(3,4)

print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")



### Operations on Tensors
#Standard numpy-like indexing and slicing
tensor = torch.ones(4, 4)
print(f"First row: {tensor[0]}")
print(f"First column: {tensor[:, 0]}")      #:表示当前这一维度的所有元素
print(f"Last column: {tensor[..., -1]}")    #...表示所有省略的维度（也就是其余所有的维度），高维时好用，如形状为[Batch_size, Channels, Height, Width]，tensor[..., -1]取所有图片、所有通道、所有高度，只取最后一列（Width）的像素
tensor[:,1] = 0
print(tensor)

#Joining tensors You can use torch.cat to concatenate a sequence of tensors along a given dimension. See also torch.stack, another tensor joining operator that is subtly different from torch.cat.
t1 = torch.cat([tensor, tensor, tensor], dim=1)  #dim=1表示按照1维度进行拼接（列）
print(t1)

#Arithmetic operations
# This computes the matrix multiplication between two tensors. y1, y2, y3 will have the same value
# ``tensor.T`` returns the transpose of a tensor
y1 = tensor @ tensor.T    #@ 是 Python 中专门用于矩阵乘法的运算符
y2 = tensor.matmul(tensor.T)    #调用张量的方法 .matmul()

y3 = torch.rand_like(y1)    #创建一个和 y1 形状一样的随机张量 y3
torch.matmul(tensor, tensor.T, out=y3)   #计算两个张量的矩阵乘法，把结果直接写进 y3 里


# This computes the element-wise product. z1, z2, z3 will have the same value
z1 = tensor * tensor       #逐元素乘法：要求两个张量的形状必须完全相同
z2 = tensor.mul(tensor)

z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)

#Single-element tensors If you have a one-element tensor, for example by aggregating all values of a tensor into one value, you can convert it to a Python numerical value using item()
agg = tensor.sum()
agg_item = agg.item()
print(agg_item, type(agg_item))  #item()：这是 PyTorch 的方法，专门用来把单元素的张量（哪怕它是 0 维标量，或者是 1x1 的矩阵）提取成普通的 Python 数字（比如 int 或 float）。

#In-place operations Operations that store the result into the operand are called in-place. They are denoted by a _ suffix. For example: x.copy_(y), x.t_(), will change x.
print(f"{tensor} \n")
tensor.add_(5)
print(tensor)



###Bridge with NumPy
#Tensors on the CPU and NumPy arrays can share their underlying memory locations, and changing one will change the other.
#Tensor to NumPy array
t = torch.ones(5)
print(f"t: {t}")
n = t.numpy()
print(f"n: {n}")

t.add_(1)
print(f"t: {t}")
print(f"n: {n}")

#NumPy array to Tensor
n = np.ones(5)
t = torch.from_numpy(n)
np.add(n, 1, out=n)
print(f"t: {t}")
print(f"n: {n}")
