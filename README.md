# DDPM - 去噪扩散概率模型

<p align="center">
  <img src="samples/samples.png" width="600">
</p>

<p align="center">
  <b>基于 PyTorch 实现的去噪扩散概率模型（Denoising Diffusion Probabilistic Models）</b>
</p>

<p align="center">
  <i>从高斯噪声中生成 MNIST 手写数字图像</i>
</p>

---

## 📖 项目简介

本项目是 **DDPM（Denoising Diffusion Probabilistic Models）** 的完整 PyTorch 实现，使用 **U-Net 噪声预测网络**在 **MNIST 数据集**上进行训练。

扩散模型是一类强大的生成模型，通过逐步向数据添加噪声（前向扩散过程），然后学习逆转这一过程（反向去噪过程），从而能够从纯随机噪声中生成高质量的图像。

### ✨ 核心特性

| 功能模块 | 说明 |
|:---|:---|
| 🧠 **U-Net 架构** | 基于 U-Net 的噪声预测网络，配备编码器-解码器结构 |
| 🔄 **扩散过程** | 完整的前向扩散和反向去噪过程实现 |
| ⏱️ **时间步嵌入** | 正弦位置编码的时间步嵌入机制 |
| 🧱 **残差块** | 带时间步信息注入的残差特征提取模块 |
| 👀 **自注意力** | 空间维度上的自注意力机制 |
| 🖼️ **MNIST 数据集** | 支持 MNIST 手写数字数据集的训练 |
| 💾 **模型保存** | 训练检查点的保存和加载功能 |
| 🎨 **图像采样** | 从高斯噪声生成新图像的采样功能 |

---

## 📁 项目结构

```text
DDPM/
│
├── model/
│   ├── DDPM.py              # DDPM 扩散过程核心实现
│   └── unet.py              # U-Net 噪声预测网络
│
├── datasets/
│   └── dataset.py           # MNIST 数据集加载器
│
├── utils/
│   └── img_utils.py         # 图像处理和保存工具函数
│
├── samples/
│   └── samples.png          # 生成的样本图像网格
│
├── model_ckpts/
│   └── ddpm.pth             # 训练完成的模型检查点
│
├── train.py                 # 模型训练脚本
├── sample.py                # 图像采样生成脚本
│
├── requirements.txt         # Python 依赖包列表
├── environment.yml          # Conda 环境配置文件
├── README.md                # 项目说明文档
└── .gitignore               # Git 忽略文件配置
```

---

## 🏗️ 模型架构详解

### 整体架构

本项目包含两个核心组件：

1. **DDPM 扩散过程**：负责前向加噪和反向去噪的数学过程
2. **U-Net 噪声预测网络**：学习预测图像中添加的噪声

### 训练流程

```text
                输入图像 x₀
                     │
                     ▼
            ┌─────────────────┐
            │   前向扩散过程    │
            │   q(xₜ | x₀)    │
            │  添加高斯噪声     │
            └────────┬────────┘
                     │
                     ▼
               含噪图像 xₜ
                     │
            ┌────────┴────────┐
            │                 │
            ▼                 ▼
       时间步 t           U-Net 模型
            │                 │
            ▼                 ▼
     时间步嵌入            噪声预测
            │                 │
            └────────┬────────┘
                     ▼
               εθ(xₜ, t)
              （预测的噪声）
                     │
                     ▼
               MSE 损失函数
           L = ||ε - εθ(xₜ, t)||²
                     │
                     ▼
              反向传播更新参数
```

**训练过程详解：**

1. 从数据集中采样原始图像 `x₀`
2. 随机采样时间步 `t ∈ {1, 2, ..., T}`
3. 根据时间步 `t` 向图像添加相应强度的高斯噪声，得到 `xₜ`
4. 将含噪图像 `xₜ` 和时间步 `t` 输入 U-Net
5. U-Net 预测图像中包含的噪声 `εθ(xₜ, t)`
6. 计算预测噪声与真实噪声之间的均方误差损失
7. 通过反向传播更新网络参数

### 采样流程

训练完成后，可以通过逆向扩散过程从纯噪声生成图像：

```text
           高斯噪声 x_T ~ N(0, I)
                     │
                     ▼
              ┌──────────────┐
              │ U-Net + t=T  │
              │  预测噪声并去噪 │
              └──────┬───────┘
                     │
                     ▼
                  x_{T-1}
                     │
                     ▼
              ┌──────────────┐
              │ U-Net + t=T-1│
              │  预测噪声并去噪 │
              └──────┬───────┘
                     │
                     ▼
                    ...
                     │
                     ▼
                   x_1
                     │
                     ▼
              ┌──────────────┐
              │  U-Net + t=1 │
              │  预测噪声并去噪 │
              └──────┬───────┘
                     │
                     ▼
                   x_0
              （生成的清晰图像）
```

**采样过程详解：**

1. 从标准正态分布采样纯随机噪声 `x_T`
2. 从时间步 `T` 开始，逐步执行去噪
3. 每一步使用 U-Net 预测当前噪声，然后减去部分噪声
4. 重复 `T` 次迭代，最终得到清晰图像 `x_0`

---

## 🔬 DDPM 扩散过程原理

### 前向扩散过程

前向扩散过程是一个逐步向原始图像添加高斯噪声的马尔可夫链：

```text
x₀ → x₁ → x₂ → ... → xₜ → ... → x_T
```

在任意时间步 `t`，可以通过以下公式直接从原始图像 `x₀` 采样得到含噪图像 `xₜ`：

```text
xₜ = √α̅ₜ · x₀ + √(1 - α̅ₜ) · ε
```

其中：
- `x₀`：原始清晰图像
- `xₜ`：时间步 `t` 的含噪图像
- `ε ~ N(0, I)`：从标准正态分布采样的高斯噪声
- `α̅ₜ`：累积噪声调度系数，控制信噪比
  - 当 `t` 较小时，`α̅ₜ` 接近 1，图像主要是原始信号
  - 当 `t` 较大时，`α̅ₜ` 接近 0，图像主要是噪声

这个重参数化技巧使得我们可以在训练时直接跳到任意时间步，而不需要递归地应用 `t` 次加噪操作。

### 反向去噪过程

反向过程是学习逐步去除噪声的过程：

```text
x_T → x_{T-1} → x_{T-2} → ... → x_1 → x_0
```

在每一步，模型需要学习条件概率分布 `p_θ(x_{t-1} | xₜ)`。通过训练神经网络预测添加的噪声 `ε`，我们可以从 `xₜ` 恢复出 `x_{t-1}`。

---

## 🧠 U-Net 噪声预测网络

### 网络结构

U-Net 采用编码器-解码器架构，包含跳跃连接以保留细节信息：

```text
输入: xₜ (B, 1, 32, 32) + 时间步 t
  │
  ▼
输入投影层 (Conv2d)
  │
  ▼
┌─────────────────┐
│   下采样块 1     │ ──┐
│  - 残差块 × 2    │   │
│  - 自注意力块     │   │
│  - 下采样 (×2)   │   │
└────────┬────────┘   │
         │            │ 跳跃连接
         ▼            │
┌─────────────────┐   │
│   下采样块 2     │ ──┼──┐
│  - 残差块 × 2    │   │  │
│  - 下采样 (×2)   │   │  │
└────────┬────────┘   │  │
         │            │  │
         ▼            │  │
┌─────────────────┐   │  │
│    中间块       │   │  │
│  - 残差块       │   │  │
│  - 自注意力块    │   │  │
│  - 残差块       │   │  │
└────────┬────────┘   │  │
         │            │  │
         ▼            │  │
┌─────────────────┐   │  │
│   上采样块 1     │ ◄─┘  │
│  - 上采样 (×2)   │      │
│  - 残差块 × 2    │      │
└────────┬────────┘      │
         │               │
         ▼               │
┌─────────────────┐      │
│   上采样块 2     │ ◄────┘
│  - 上采样 (×2)   │
│  - 残差块 × 2    │
│  - 自注意力块     │
└────────┬────────┘
         │
         ▼
输出投影层 (Conv2d)
         │
         ▼
输出: εθ(xₜ, t) (B, 1, 32, 32)
```

### 时间步嵌入

时间步信息通过正弦位置编码转换为高维嵌入向量：

```python
# 正弦位置编码
position = t.unsqueeze(1)
div_term = exp(arange(0, d_model, 2) * -(log(10000.0) / d_model))

time_emb = zeros(batch_size, d_model)
time_emb[:, 0::2] = sin(position * div_term)
time_emb[:, 1::2] = cos(position * div_term)
```

这种编码方式使得模型能够：
- 区分不同的时间步
- 捕捉时间步之间的相对关系
- 提供连续且平滑的时间表示

### 残差块

残差块结合了卷积特征提取和时间步信息注入：

```text
输入特征 (B, C, H, W)
         │
         ├────────────────────┐（残差连接）
         │                    │
         ▼                    │
    GroupNorm                 │
         │                    │
         ▼                    │
      SiLU 激活               │
         │                    │
         ▼                    │
     Conv2d 3×3               │
         │                    │
         ▼                    │
    时间步嵌入 ──► Linear ──► 加法
         │
         ▼
    GroupNorm
         │
         ▼
      SiLU 激活
         │
         ▼
     Conv2d 3×3
         │
         ▼         ┌──────────┘
       加法 ◄───────┘
         │
         ▼
   输出特征 (B, C, H, W)
```

时间步嵌入通过线性投影后加到特征图上，使得网络能够根据当前时间步调整去噪策略。

### 自注意力块

自注意力机制用于建模特征图中不同空间位置之间的长程依赖关系：

```text
输入特征: (B, C, H, W)
         │
         ├────────────────────┐（残差连接）
         │                    │
         ▼                    │
  Reshape: (B, H×W, C)        │
         │                    │
         ├──────┬──────┐      │
         │      │      │      │
         ▼      ▼      ▼      │
    Linear Linear Linear      │
         │      │      │      │
         ▼      ▼      ▼      │
         Q      K      V      │
         │      │      │      │
         └──┬───┴──┐   │      │
            │      │   │      │
            ▼      ▼   │      │
        Attention(Q,K) │      │
                │      │      │
                ▼      ▼      │
            Softmax    │      │
                │      │      │
                └──×───┘      │
                   │           │
                   ▼           │
                  V·A          │
                   │           │
                   ▼           │
                Linear         │
                   │           │
                   ▼           │
         Reshape: (B, C, H, W) │
                   │           │
                   ▼           │
                 加法 ◄─────────┘
                   │
                   ▼
              输出特征
```

**注意力计算公式：**

```text
Attention(Q, K, V) = softmax(Q·Kᵀ / √dₖ) · V
```

其中：
- `Q`（Query）：查询向量，表示"我在寻找什么"
- `K`（Key）：键向量，表示"我有什么信息"
- `V`（Value）：值向量，表示"具体的信息内容"
- `dₖ`：键向量的维度，用于缩放以稳定梯度

---

## ⚙️ 环境配置

### 系统要求

| 组件 | 版本 |
|:---|:---|
| Python | 3.10 |
| PyTorch | 2.5.1 |
| torchvision | 0.20.1 |
| matplotlib | 3.10.9 |
| Pillow | 12.3.0 |
| tqdm | 4.70.0 |

### 方法一：使用 Conda 环境文件（推荐）

项目提供了预配置的 `environment.yml` 文件，可一键创建环境：

```bash
# 创建环境
conda env create -f environment.yml

# 激活环境
conda activate ddpm
```

### 方法二：手动创建环境

如果需要手动配置，可以按以下步骤操作：

```bash
# 创建新的 Conda 环境
conda create -n ddpm python=3.10

# 激活环境
conda activate ddpm

# 安装依赖包
pip install -r requirements.txt
```

> **注意事项**
> 
> - PyTorch 的 GPU 支持依赖于系统的 NVIDIA 驱动和 CUDA 版本
> - 不同机器的 CUDA 兼容性可能有所差异
> - 如需 GPU 加速，请根据自己的 CUDA 版本安装对应的 PyTorch 版本
> - 可访问 [PyTorch 官网](https://pytorch.org/) 获取适配的安装命令

---

## 📦 数据集说明

本项目使用经典的 **MNIST 手写数字数据集**进行训练。

### 数据集特性

- **内容**：70,000 张手写数字图像（0-9）
  - 训练集：60,000 张
  - 测试集：10,000 张
- **图像尺寸**：28×28 像素（本项目调整为 32×32）
- **通道数**：1（灰度图像）
- **像素值范围**：0-255（训练时归一化到 [-1, 1]）

### 自动下载

数据集会在首次运行训练脚本时通过 `torchvision` 自动下载，无需手动准备：

```python
# 代码会自动执行以下操作
dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,  # 自动下载
    transform=transforms
)
```

### 数据预处理

训练时会对图像进行以下预处理：

```text
原始图像 (28×28)
      ↓
调整大小 (32×32)
      ↓
转换为 Tensor
      ↓
归一化到 [-1, 1]
      ↓
输入模型
```

---

## 🚀 使用指南

### 1. 环境准备

```bash
# 克隆或下载项目
cd DDPM

# 创建并激活 Conda 环境
conda env create -f environment.yml
conda activate ddpm
```

### 2. 训练模型

运行训练脚本开始训练：

```bash
python train.py
```

**训练配置参数：**

| 参数 | 默认值 | 说明 |
|:---|:---:|:---|
| 数据集 | MNIST | 训练使用的数据集 |
| 图像通道数 | 1 | 灰度图像 |
| 图像尺寸 | 32×32 | 输入图像大小 |
| 基础通道数 | 64 | U-Net 的基础特征通道数 |
| 扩散步数 T | 1000 | 前向扩散的总时间步数 |
| 批次大小 | 128 | 每个训练批次的样本数 |
| 学习率 | 1e-4 | Adam 优化器学习率 |
| 训练轮数 | 5 | 完整遍历数据集的次数 |
| 优化器 | AdamW | 带权重衰减的 Adam |
| 损失函数 | MSE | 均方误差损失 |

**训练过程示例输出：**

```text
Epoch 1/5:
  100%|████████████| 469/469 [02:15<00:00,  3.46batch/s]
  Loss: 0.0234

Epoch 2/5:
  100%|████████████| 469/469 [02:14<00:00,  3.48batch/s]
  Loss: 0.0198

...

模型已保存到: model_ckpts/ddpm.pth
```

训练完成后，模型权重会自动保存到 `model_ckpts/ddpm.pth`。

### 3. 生成图像

使用训练好的模型生成新的手写数字图像：

```bash
python sample.py
```

**采样过程：**

1. 加载训练好的模型检查点
2. 从标准正态分布采样初始噪声 `x_T`
3. 执行 1000 步反向去噪过程
4. 将生成的图像保存为网格图

**生成的图像保存位置：**

```text
samples/samples.png  # 生成的图像网格
```

### 4. 查看结果

生成的图像会以网格形式保存，可以直接打开查看：

```bash
# Linux
xdg-open samples/samples.png

# macOS
open samples/samples.png

# Windows
start samples/samples.png
```

---

## 📊 训练过程详解

### 单次训练迭代

每个训练批次执行以下步骤：

```python
# 1. 从数据集采样一批图像
x_0 = next(dataloader)  # shape: (B, 1, 32, 32)

# 2. 随机采样时间步
t = torch.randint(0, T, (B,))  # 范围: [0, 999]

# 3. 采样高斯噪声
eps = torch.randn_like(x_0)  # shape: (B, 1, 32, 32)

# 4. 前向扩散：根据时间步添加噪声
x_t = ddpm.q_sample(x_0, t, eps)
# x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

# 5. 使用 U-Net 预测噪声
eps_theta = ddpm.eps_model(x_t, t)

# 6. 计算损失
loss = F.mse_loss(eps_theta, eps)

# 7. 反向传播和参数更新
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### 损失函数

训练目标是最小化预测噪声与真实噪声之间的均方误差：

```text
L = 𝔼[||ε - εθ(xₜ, t)||²]

其中：
- ε: 真实添加的高斯噪声
- εθ(xₜ, t): U-Net 预测的噪声
- 𝔼: 对所有样本和时间步的期望
```

这个简化的目标函数（相比原论文的变分下界）在实践中效果更好。

### 噪声调度

噪声调度决定了不同时间步的噪声强度。本项目使用线性调度：

```python
beta_start = 0.0001
beta_end = 0.02
betas = torch.linspace(beta_start, beta_end, T)

alphas = 1 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
```

这样设置使得：
- 早期时间步（t 小）：噪声较弱，图像保留较多信息
- 后期时间步（t 大）：噪声较强，图像接近纯噪声

---

## 🎨 图像生成详解

### 采样算法

反向采样过程遵循以下迭代公式：

```python
# 初始化为纯噪声
x = torch.randn(n_samples, 1, 32, 32)  # x_T ~ N(0, I)

# 从 T 到 1 逐步去噪
for t in reversed(range(T)):
    # 时间步 t 转换为 tensor
    t_batch = torch.full((n_samples,), t, dtype=torch.long)
    
    # 使用 U-Net 预测噪声
    eps_theta = model(x, t_batch)
    
    # 计算去噪后的图像（根据 DDPM 论文的采样公式）
    alpha_t = alphas[t]
    alpha_bar_t = alphas_cumprod[t]
    
    # 预测 x_0
    x_0_pred = (x - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
    
    # 采样 x_{t-1}
    if t > 0:
        noise = torch.randn_like(x)
        x = ... # 根据论文公式计算
    else:
        x = x_0_pred
```

### 生成图像的保存

采样完成后，图像会被转换为可视化格式并保存：

```python
# 将 [-1, 1] 范围的 tensor 转换为 [0, 255] 的图像
images = (x * 0.5 + 0.5).clamp(0, 1)
images = (images * 255).to(torch.uint8)

# 保存为网格图
grid = make_grid(images, nrow=8)
save_image(grid, 'samples/samples.png')
```

---

## 📈 实验结果

### 生成样本展示

<p align="center">
  <img src="samples/samples.png" width="600">
</p>

<p align="center">
  <i>训练 5 个 epoch 后，模型能够从纯高斯噪声生成清晰的 MNIST 手写数字</i>
</p>

### 模型性能

- **训练时间**：在配备 GPU 的机器上，5 个 epoch 约需 10-15 分钟
- **生成质量**：生成的数字清晰可辨，具有多样性
- **模型大小**：保存的检查点文件约 50-100 MB

### 生成过程可视化

从噪声到清晰图像的去噪过程示例：

```text
x_T (噪声) → x_800 → x_600 → x_400 → x_200 → x_0 (清晰图像)
   ███         ▓▓█        ▒▒▓        ░▒▒        123
   ███         ▓▓█        ▒▓▓        ░▒░        789
```

---

## 🔧 自定义与扩展

### 修改训练参数

可以在 [train.py](train.py) 中调整训练配置：

```python
# 增加训练轮数以提高质量
epochs = 10  # 默认: 5

# 调整批次大小（根据显存大小）
batch_size = 256  # 默认: 128

# 修改学习率
learning_rate = 2e-4  # 默认: 1e-4

# 调整扩散步数
timesteps = 2000  # 默认: 1000
```

### 使用其他数据集

可以替换数据集以生成不同类型的图像：

```python
# 例如：使用 Fashion-MNIST
from torchvision.datasets import FashionMNIST

dataset = FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
```

### 调整网络架构

在 [unet.py](model/unet.py) 中可以修改 U-Net 的复杂度：

```python
# 增加基础通道数以提升模型容量
base_channels = 128  # 默认: 64

# 调整网络深度
num_res_blocks = 3  # 每个分辨率级别的残差块数量
```

---

## 📚 参考资料

### 原始论文

**Denoising Diffusion Probabilistic Models**

作者：Jonathan Ho, Ajay Jain, Pieter Abbeel

发表：NeurIPS 2020

📄 论文链接：[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)

**论文核心贡献：**
- 提出了基于扩散过程的生成模型框架
- 简化了训练目标为简单的噪声预测任务
- 证明了扩散模型能够生成高质量图像

### 实现参考

本项目的实现参考了以下优秀资源：

🔗 [LabML Annotated Deep Learning Paper Implementations](https://github.com/labmlai/annotated_deep_learning_paper_implementations)

- 提供了详细的代码注释和原理解释
- 包含多种深度学习论文的复现实现

### 扩展阅读

如果你想深入了解扩散模型，推荐以下资源：

1. **DDIM (Denoising Diffusion Implicit Models)**
   - 更快的采样方法
   - 论文：[arXiv:2010.02502](https://arxiv.org/abs/2010.02502)

2. **Improved DDPM**
   - 改进的噪声调度和损失函数
   - 论文：[arXiv:2102.09672](https://arxiv.org/abs/2102.09672)

3. **Stable Diffusion**
   - 在潜在空间中进行扩散的大规模文生图模型
   - 论文：[arXiv:2112.10752](https://arxiv.org/abs/2112.10752)

---

## 🛠️ 故障排查

### 常见问题

**Q: 训练时显存不足怎么办？**

A: 可以尝试以下方法：
```python
# 减小批次大小
batch_size = 64  # 或更小

# 减少网络通道数
base_channels = 32
```

**Q: 生成的图像质量不佳？**

A: 可能的改进方向：
- 增加训练轮数（epochs）
- 检查学习率是否合适
- 确保训练损失正常下降
- 尝试更长的扩散步数（T）

**Q: 采样速度太慢？**

A: 扩散模型需要 T 步迭代，可以考虑：
- 使用 DDIM 等快速采样方法
- 减少扩散步数 T（可能略微降低质量）
- 确保使用 GPU 加速

**Q: 如何在 CPU 上训练？**

A: 修改代码中的设备设置：
```python
device = 'cpu'  # 默认: 'cuda' if available
```

注意：CPU 训练会非常慢，不推荐。

---

## 📝 许可证

本项目仅供学习和研究使用。

**使用建议：**
- ✅ 用于学习扩散模型原理
- ✅ 作为科研项目的基础代码
- ✅ 修改和扩展以适应自己的需求
- ❌ 不建议用于商业用途（未经充分测试）

---

## 🤝 贡献与反馈

如果你发现代码中的问题或有改进建议，欢迎：

- 提交 Issue 报告问题
- 提交 Pull Request 改进代码
- 分享你的训练结果和改进经验

---

## 📮 联系方式

如有任何问题或建议，请通过以下方式联系：

- 💬 提交 GitHub Issue
- 📧 发送邮件反馈

---

<p align="center">
  <b>⭐ 如果这个项目对你有帮助，欢迎 Star 支持！</b>
</p>

<p align="center">
  <i>让我们一起探索生成式 AI 的奇妙世界 🚀</i>
</p>
