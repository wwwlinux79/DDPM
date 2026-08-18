# DDPM

A PyTorch implementation of **Denoising Diffusion Probabilistic Models (DDPM)**.

This project implements a DDPM model with a **U-Net noise prediction network** and trains it on the **MNIST dataset**.

The implementation includes the forward diffusion process, reverse denoising process, sinusoidal timestep embedding, residual blocks, and self-attention blocks.

---

## ✨ Generated Samples

<p align="center">
  <img src="samples/samples.png" width="600">
</p>

<p align="center">
  <i>Generated MNIST samples from Gaussian noise.</i>
</p>

---

## 🚀 Features

| Feature | Description |
|:---|:---|
| 🧠 U-Net | U-Net based noise prediction network |
| 🔄 Diffusion | Forward and reverse diffusion processes |
| ⏱️ Time Embedding | Sinusoidal timestep embedding |
| 🧱 Residual Blocks | Residual feature extraction |
| 👀 Attention | Self-attention over spatial features |
| 🖼️ MNIST | MNIST dataset support |
| 💾 Checkpoint | Save and load trained models |
| 🎨 Sampling | Generate images from Gaussian noise |

---

## 🏗️ Model Architecture

The project consists of two main components:

1. **DDPM diffusion process**
2. **U-Net noise prediction network**

The overall pipeline is:

```text
                 Input Image x₀
                       │
                       ▼
              ┌─────────────────┐
              │ Forward Diffusion│
              │   q(xₜ | x₀)    │
              └────────┬────────┘
                       │
                       ▼
                 Noisy Image xₜ
                       │
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
        Timestep t         U-Net Model
              │                 │
              ▼                 ▼
       Time Embedding      Noise Prediction
              │                 │
              └────────┬────────┘
                       ▼
                  εθ(xₜ, t)
                       │
                       ▼
                MSE Loss with ε
                       │
                       ▼
                  Model Training
```

During sampling, the process is reversed:

```text
              Gaussian Noise
                   x_T
                    │
                    ▼
               U-Net + t
                    │
                    ▼
                 x_{T-1}
                    │
                    ▼
               U-Net + t
                    │
                    ▼
                  ...
                    │
                    ▼
                  x_1
                    │
                    ▼
               U-Net + t
                    │
                    ▼
                  x_0
                    │
                    ▼
             Generated Image
```

---

## 📁 Project Structure

```text
DDPM/
│
├── model/
│   ├── DDPM.py              # DDPM diffusion process
│   └── unet.py              # U-Net noise prediction network
│
├── datasets/
│   └── dataset.py           # MNIST dataset
│
├── utils/
│   └── img_utils.py         # Image processing and saving utilities
│
├── samples/
│   └── samples.png          # Generated samples
│
├── model_ckpts/
│   └── ddpm.pth             # Trained model checkpoint
│
├── train.py                 # Training script
├── sample.py                # Sampling script
├── requirements.txt         # Python dependencies
├── README.md
└── .gitignore
```

---

## ⚙️ Environment

The project was developed using:

| Component | Version |
|:---|:---|
| Python | 3.10 |
| PyTorch | See `requirements.txt` |
| torchvision | See `requirements.txt` |
| tqdm | See `requirements.txt` |
| Pillow | See `requirements.txt` |

### Create Environment

```bash
conda create -n ddpm python=3.10
conda activate ddpm
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dataset

This project uses the **MNIST** dataset.

The dataset is automatically downloaded by `torchvision` when running the training script.

The images are processed and resized to:

```text
32 × 32
```

with:

```text
1 input channel
```

---

## 🔥 Training

Run the training script:

```bash
python train.py
```

The default configuration trains the model for **5 epochs**.

The training process samples a random timestep `t`, adds Gaussian noise to the original image, and trains the U-Net to predict the added noise.

The basic training process is:

```text
        Original Image
              │
              ▼
        Sample timestep t
              │
              ▼
       Add Gaussian Noise
              │
              ▼
             xₜ
              │
              ▼
           U-Net
              │
              ▼
       Predicted Noise εθ
              │
              ▼
          MSE Loss
              │
              ▼
        Update Parameters
```

The trained model is saved to:

```text
model_ckpts/ddpm.pth
```

---

## 📊 Training Configuration

The current default configuration is:

| Parameter | Value |
|:---|:---:|
| Dataset | MNIST |
| Image Channels | 1 |
| Image Size | 32 × 32 |
| Base Channels | 64 |
| Diffusion Steps | 1000 |
| Batch Size | 128 |
| Learning Rate | 1e-4 |
| Epochs | 5 |
| Optimizer | AdamW |
| Loss Function | MSE |

---

## 🔄 DDPM Diffusion Process

### Forward Diffusion

The forward diffusion process gradually adds Gaussian noise to the original image:

```text
x₀
 │
 ▼
x₁
 │
 ▼
x₂
 │
 ▼
⋮
 │
 ▼
xₜ
 │
 ▼
x_T
```

The noisy image can be sampled using:

```text
xₜ = √α̅ₜ x₀ + √(1 - α̅ₜ) ε
```

where:

- `x₀` is the original image
- `xₜ` is the noisy image at timestep `t`
- `ε ~ N(0, I)` is Gaussian noise
- `α̅ₜ` controls the noise level

---

## 🧠 Noise Prediction

The U-Net receives the noisy image and timestep:

```text
xₜ
 t
```

and predicts the noise added to the image:

```text
εθ(xₜ, t)
```

The training objective is the mean squared error between the predicted noise and the actual noise:

```text
L = MSE(εθ(xₜ, t), ε)
```

The corresponding training procedure is:

```python
x_t = ddpm.q_sample(x_0, t, eps)

eps_theta = ddpm.eps_model(x_t, t)

loss = loss_fn(eps_theta, eps)
```

---

## 🧩 U-Net Architecture

The U-Net consists of:

```text
Input
  │
  ▼
Input Projection
  │
  ▼
Down Blocks
  │
  ├── Residual Blocks
  ├── Time Embedding
  └── Attention Blocks
  │
  ▼
Middle Block
  │
  ├── Residual Block
  ├── Attention Block
  └── Residual Block
  │
  ▼
Up Blocks
  │
  ├── Upsampling
  ├── Residual Blocks
  └── Attention Blocks
  │
  ▼
Output Projection
  │
  ▼
Predicted Noise
```

### Residual Blocks

The residual blocks combine convolutional feature extraction with timestep information.

The timestep embedding is projected and added to the feature representation.

```text
Image Feature
      │
      ▼
 GroupNorm
      │
      ▼
    SiLU
      │
      ▼
   Conv2D
      │
      │       Time Embedding
      │             │
      │             ▼
      │       Linear Projection
      │             │
      └───────► Addition
                    │
                    ▼
                 Conv2D
                    │
                    ▼
              Residual Output
```

---

## 👀 Attention Blocks

Self-attention is used to model relationships between different spatial locations.

For a feature map:

```text
(B, C, H, W)
```

the spatial dimensions are flattened:

```text
(B, H × W, C)
```

The model then computes:

```text
Q = XW_Q
K = XW_K
V = XW_V
```

and performs scaled dot-product attention:

```text
Attention(Q,K,V)
=
softmax(QKᵀ / √dₖ)V
```

The resulting features are projected back to the original spatial representation:

```text
(B, H × W, C)
        │
        ▼
(B, C, H, W)
```

---

## 🎨 Sampling

After training, generated images can be obtained using:

```bash
python sample.py
```

Sampling starts from Gaussian noise:

```text
x_T ~ N(0, I)
```

and performs the reverse diffusion process:

```text
x_T
 │
 ▼
x_{T-1}
 │
 ▼
x_{T-2}
 │
 ▼
 ⋮
 │
 ▼
x_1
 │
 ▼
x_0
```

The final output is converted into an image and saved in the `samples/` directory.

---

## 📈 Results

The trained model is able to generate handwritten digit images from pure Gaussian noise.

### Generated Samples

<p align="center">
  <img src="samples/samples.png" width="600">
</p>

<p align="center">
  <i>MNIST samples generated by the trained DDPM model.</i>
</p>

---

## 🛠️ Usage

### 1. Train the model

```bash
python train.py
```

### 2. Generate samples

```bash
python sample.py
```

### 3. View generated images

Generated images are saved under:

```text
samples/
```

The trained checkpoint is stored under:

```text
model_ckpts/
```

---

## 📚 References

### DDPM Paper

Ho, J., Jain, A., & Abbeel, P. (2020).

**Denoising Diffusion Probabilistic Models.**

[Paper on arXiv](https://arxiv.org/abs/2006.11239)

### Implementation Reference

This implementation is inspired by the annotated implementation from LabML:

[LabML Annotated Deep Learning Paper Implementations](https://github.com/labmlai/annotated_deep_learning_paper_implementations)

---

## 📄 License

This project is intended for learning and research purposes.