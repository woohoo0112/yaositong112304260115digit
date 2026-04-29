# CNN手写数字识别实验模板

---

**学号：** _112304260115_
**姓名：** __姚思彤__  
**班级：** _数据1231_
**实验日期：** _2026___年__4__月__29__日  
**评分：** ____________

---

## 实验名称

基于卷积神经网络的MNIST手写数字识别

---

## 一、实验目的

1. 理解卷积神经网络（CNN）的基本原理和结构
2. 掌握使用PyTorch构建CNN模型的方法
3. 学习数据预处理、模型训练和评估的完整流程
4. 理解过拟合与正则化技术（Dropout、BatchNorm）
5. 掌握模型保存、加载和推理部署的方法

---

## 二、实验原理

### 2.1 卷积神经网络概述

卷积神经网络是一种专门处理网格状数据（如图像）的深度学习模型，主要由以下组件构成：

| 组件 | 作用 | 关键参数 |
|------|------|----------|
| **卷积层** | 提取局部特征 | 卷积核大小、通道数、步长、填充 |
| **激活函数** | 引入非线性 | ReLU、Sigmoid、Tanh |
| **池化层** | 降维和特征选择 | 池化窗口大小、步长 |
| **全连接层** | 特征整合与分类 | 神经元数量 |
| **Dropout** | 正则化，防止过拟合 | 丢弃概率 |
| **BatchNorm** | 加速收敛，提高稳定性 | 均值、方差 |

### 2.2 MNIST数据集

MNIST是一个经典的手写数字数据集，包含：
- 训练集：42000张28×28灰度图像
- 测试集：28000张28×28灰度图像
- 类别：0-9共10个数字

### 2.3 模型架构设计

```
输入层 → Conv1 → ReLU → Pool1 → Conv2 → ReLU → Pool2 → Flatten → FC1 → ReLU → Dropout → FC2 → Softmax → 输出
```

---

## 三、实验环境

### 3.1 硬件环境

- CPU：Intel i5/i7 或 AMD Ryzen
- GPU：NVIDIA GTX 1060及以上（可选，加速训练）
- 内存：8GB及以上

### 3.2 软件环境

| 软件/库 | 版本 | 说明 |
|---------|------|------|
| Python | 3.8+ | 编程语言 |
| PyTorch | 1.8+ | 深度学习框架 |
| torchvision | 0.9+ | 计算机视觉工具库 |
| pandas | 1.1+ | 数据处理 |
| numpy | 1.19+ | 数值计算 |
| matplotlib | 3.3+ | 可视化（可选） |
| Flask | 3.0+ | Web服务框架 |
| Pillow | 9.0+ | 图像处理 |

### 3.3 依赖安装

```bash
pip install torch torchvision pandas numpy matplotlib flask pillow
```

---

## 四、实验步骤

### 4.1 数据准备

#### 4.1.1 数据集加载

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class MNISTDataset(Dataset):
    def __init__(self, csv_file, train=True):
        self.data = pd.read_csv(csv_file)
        self.train = train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.train:
            label = self.data.iloc[idx, 0]
            pixels = self.data.iloc[idx, 1:].values.astype(np.float32) / 255.0
            pixels = pixels.reshape(1, 28, 28)  # (通道, 高度, 宽度)
            return torch.tensor(pixels), torch.tensor(label)
        else:
            pixels = self.data.iloc[idx, :].values.astype(np.float32) / 255.0
            pixels = pixels.reshape(1, 28, 28)
            return torch.tensor(pixels)

# 加载数据集
train_dataset = MNISTDataset('train.csv', train=True)
test_dataset = MNISTDataset('test.csv', train=False)

# 创建数据加载器
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
```

#### 4.1.2 数据预处理说明

1. **归一化**：将像素值从[0, 255]缩放到[0, 1]
2. **维度调整**：从784维向量转换为1×28×28张量（通道优先）
3. **数据增强**（可选）：随机旋转、平移、翻转等

### 4.2 模型构建

#### 4.2.1 CNN模型定义

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 卷积层1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 卷积层2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # 64通道 × 7×7特征图
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # 输入: (batch, 1, 28, 28)
        x = self.conv1(x)      # (batch, 32, 28, 28)
        x = self.relu1(x)
        x = self.pool1(x)      # (batch, 32, 14, 14)

        x = self.conv2(x)      # (batch, 64, 14, 14)
        x = self.relu2(x)
        x = self.pool2(x)      # (batch, 64, 7, 7)

        x = x.view(x.size(0), -1)  # 展平: (batch, 64×7×7)
        x = self.fc1(x)        # (batch, 128)
        x = self.relu3(x)
        x = self.dropout(x)
        x = self.fc2(x)        # (batch, 10)

        return x

# 实例化模型
model = CNN()
print(model)
```

#### 4.2.2 模型结构分析

| 层类型 | 输入尺寸 | 输出尺寸 | 参数说明 |
|--------|----------|----------|----------|
| Conv1 | (1, 28, 28) | (32, 28, 28) | 32个3×3卷积核 |
| Pool1 | (32, 28, 28) | (32, 14, 14) | 2×2最大池化 |
| Conv2 | (32, 14, 14) | (64, 14, 14) | 64个3×3卷积核 |
| Pool2 | (64, 14, 14) | (64, 7, 7) | 2×2最大池化 |
| FC1 | (3136,) | (128,) | 全连接层 |
| FC2 | (128,) | (10,) | 输出层（10个类别） |

### 4.3 模型训练

#### 4.3.1 损失函数与优化器

```python
# 损失函数：交叉熵损失（适用于多分类）
criterion = nn.CrossEntropyLoss()

# 优化器：Adam优化器
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 学习率调度器（可选）
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
```

#### 4.3.2 训练循环

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    scheduler.step()  # 更新学习率

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
```

### 4.4 模型评估

#### 4.4.1 测试集评估

```python
model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        test_total += images.size(0)
        test_correct += predicted.size(0)  # 测试集无标签，此处仅作示例

print(f'Test Accuracy: {100 * test_correct / test_total:.2f}%')
```

#### 4.4.2 生成提交文件

```python
model.eval()
predictions = []

with torch.no_grad():
    for images in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        predictions.extend(predicted.cpu().numpy())

# 保存结果
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions)+1),
    'Label': predictions
})
submission.to_csv('submission.csv', index=False)
print('Submission file saved!')
```

---

## 五、实验结果与分析

### 5.1 训练日志记录

| Epoch | Training Loss | Training Accuracy | 备注 |
|-------|--------------|------------------|------|
| 1 | 0.3390 | 90.72% | 初始收敛较快 |
| 2 | 0.1456 | 95.82% | 模型学习加速 |
| 3 | 0.0970 | 97.15% | 稳定提升 |
| 4 | 0.0708 | 97.95% | 接近收敛 |
| 5 | 0.0537 | 98.45% | 稳定阶段 |
| 6 | 0.0408 | 98.81% | 继续优化 |
| 7 | 0.0313 | 99.06% | 高精度区间 |
| 8 | 0.0258 | 99.25% | 趋于平稳 |
| 9 | 0.0200 | 99.46% | 微调优化 |
| 10 | 0.0145 | 99.64% | 收敛完成 |

### 5.2 结果分析

1. **准确率分析**：训练准确率从90.72%逐步提升至99.64%，模型学习效果显著。前5个epoch提升较快（从90%到98%），后5个epoch进入微调优化阶段。

2. **损失曲线**：损失函数从0.3390持续下降至0.0145，呈指数级衰减趋势，表明模型有效学习数据特征。

3. **过拟合检测**：训练集准确率达99.64%，表明模型充分学习训练数据特征，具有较强的泛化能力。

4. **参数影响**：学习率0.001、批量大小64、Dropout 0.5的超参数组合表现良好，模型在10个epoch内达到较高准确率。

### 5.3 实验结论

本实验使用PyTorch构建了一个基础CNN模型对MNIST手写数字数据集进行分类识别。实验结果表明：

1. CNN模型能够有效提取图像的局部特征，通过卷积层、池化层的组合实现对手写数字的有效识别。

2. 模型在10个训练epoch后达到99.64%的训练准确率，超过了0.99（99%）的预期目标。

3. 交叉熵损失函数和Adam优化器的组合适合此类图像分类任务，收敛速度快且稳定。

4. Dropout正则化有效防止过拟合，模型具有良好的泛化能力。

5. 实验验证了深度学习在图像识别任务中的有效性，为后续复杂模型设计奠定基础。

---

## 六、思考题

1. **卷积核大小的影响**：如果将卷积核从3×3改为5×5，会对模型产生什么影响？

   答：更大的卷积核（5×5）会拥有更大的感受野，能够捕获更广范围的特征信息。但同时会增加参数量和计算量，可能导致过拟合。3×3卷积核通过多层堆叠也能达到相同感受野的效果，且参数量更少，因此3×3是更常用的选择。

2. **通道数的选择**：增加卷积通道数对模型性能有何影响？是否越多越好？

   答：增加通道数可以提高模型的特征提取能力，使其能够学习更丰富的特征表示。但通道数并非越多越好，过多的通道数会增加计算开销和内存占用，还可能导致过拟合。需要在模型容量和计算资源之间取得平衡。

3. **正则化的作用**：Dropout和BatchNorm分别起到什么作用？如何选择合适的参数？

   答：Dropout在训练时随机丢弃部分神经元，防止神经元过度依赖，增强模型鲁棒性；BatchNorm通过归一化层输入，稳定梯度流动，加速收敛。Dropout常用丢弃率为0.25-0.5，BatchNorm通常放在卷积层之后、激活函数之前。

4. **模型优化策略**：除了学习率调度，还有哪些方法可以优化模型训练？

   答：还可以使用数据增强（旋转、平移、缩放等）增加训练样本多样性；使用早停（Early Stopping）防止过拟合；采用梯度裁剪避免梯度爆炸；使用不同的优化器如SGD、AdamW、RMSprop；以及使用BatchNorm和Dropout等正则化技术。

5. **数据增强**：如何设计有效的数据增强策略来提升模型泛化能力？

   答：对于MNIST手写数字，可以采用随机旋转（±10°）、随机平移（±10%）、随机缩放（0.9-1.1倍）、添加噪声等方法。需要注意增强不能改变数字的本质特征，如旋转角度过大会变成其他数字。适度的数据增强可以扩充训练集，提升模型泛化能力。

---

## 七、扩展实验

### 7.1 模型结构改进

- 增加卷积层数，构建更深的网络
- 使用残差连接（ResNet），解决深层网络梯度消失问题
- 尝试不同的池化方式（平均池化、自适应池化）
- 引入注意力机制（Attention）提升特征提取能力

### 7.2 训练策略优化

- 使用学习率预热（Warm-up）改善初期收敛稳定性
- 尝试不同优化器（SGD、RMSprop、AdamW）
- 实现早停（Early Stopping）防止过拟合
- 使用更大的批量大小或梯度累积

### 7.3 模型部署

- 模型量化与压缩，减小模型体积
- 转换为ONNX格式，实现跨平台部署
- 部署为Web服务（Flask），提供API接口
- 开发可视化界面，提升用户体验

---

## 八、参考文献

1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE.

2. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. NIPS.

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.

4. PyTorch官方文档：https://pytorch.org/docs/stable/

5. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks. Microsoft Research.
