# GPU Performance Benchmark & Deep Learning Showcase

TLDR: I bought a pc and wanted to mess around with the gpu.

## Overview

This project benchmarks an **NVIDIA RTX 5070 Ti** (Blackwell architecture) by training a ResNet-18 image classifier on CIFAR-10, while visualizing GPU performance metrics and CNN feature learning in real-time.

---

## Hardware Under Test

| Component | Specification |
|-----------|---------------|
| **GPU** | NVIDIA GeForce RTX 5070 Ti (16GB VRAM) |
| **Architecture** | Blackwell (sm_120) |
| **CPU** | AMD Ryzen 9 9900X (12-core) |
| **CUDA** | 12.8 |
| **PyTorch** | 2.11.0 (nightly with Blackwell support) |

---

## What We're Benchmarking

### GPU Performance Metrics
- **Utilization %** - How much of the GPU's compute capacity is being used
- **Memory Usage** - VRAM consumption (target: maximize without OOM)
- **Temperature** - Thermal performance under sustained load
- **Power Draw** - Watts consumed (RTX 5070 Ti TDP: 300W)
- **Throughput** - Images processed per second

### Training Performance
- **Accuracy** - Target: 95%+ on CIFAR-10 test set
- **Convergence Speed** - How quickly the model learns
- **Training Time** - Total wall-clock time for 200 epochs

---

## What You Should Learn

### 1. CNN Fundamentals

**Convolutional Neural Networks** learn hierarchical features:

```
Input Image (32x32x3)
    ↓
[Conv Layer 1] → Edge detectors, color blobs
    ↓
[Conv Layer 2] → Textures, simple patterns
    ↓
[Conv Layer 3] → Parts (wheels, eyes, wings)
    ↓
[Conv Layer 4] → Objects (cars, animals, planes)
    ↓
[Fully Connected] → Classification (10 classes)
```

### 2. ResNet vs Simple CNN

| Aspect | Simple CNN | ResNet |
|--------|------------|--------|
| **Architecture** | Sequential conv blocks | Conv blocks + skip connections |
| **Depth** | Limited (vanishing gradients) | Can be very deep (18-152+ layers) |
| **Skip Connections** | None | `output = F(x) + x` |
| **CIFAR-10 Accuracy** | ~90-92% | ~93-95%+ |
| **Training Stability** | Good for shallow | Excellent for deep |

**Why skip connections matter:**
```python
# Simple CNN: gradients must flow through every layer
output = layer3(layer2(layer1(x)))

# ResNet: gradients can "skip" layers via identity shortcut
output = layer3(layer2(layer1(x))) + x  # ← gradient highway
```

### 3. Training Techniques for High Accuracy

| Technique | Purpose | Our Setting |
|-----------|---------|-------------|
| **Large Batch** | Maximize GPU utilization | 2048 |
| **Learning Rate Scaling** | Stability with large batches | 0.4 (sqrt scaling) |
| **Warmup** | Prevent early divergence | 10 epochs |
| **Cosine Annealing** | Smooth LR decay | Yes |
| **Label Smoothing** | Prevent overconfidence | 0.1 |
| **Mixup** | Data augmentation, regularization | α=1.0 |
| **Cutout** | Occlusion robustness | 16x16 patches |
| **TrivialAugment** | Automated augmentation | Yes |
| **Mixed Precision (FP16)** | 2x memory efficiency, faster | Yes |

### 4. Data Augmentation Pipeline

```
Original Image
    ↓
[RandomCrop 32x32, padding=4] → Spatial variation
    ↓
[RandomHorizontalFlip] → Mirror invariance
    ↓
[TrivialAugmentWide] → Auto color/geometric transforms
    ↓
[Normalize] → Zero-mean, unit variance
    ↓
[Cutout 16x16] → Occlusion robustness
    ↓
[Mixup (50% chance)] → Interpolate with another image
```

### 5. Understanding the Visualizations

#### `filters.png` - Learned Convolutional Filters
- Shows the 64 learned 3x3 kernels from the first conv layer
- **What to look for:**
  - Edge detectors (horizontal, vertical, diagonal)
  - Color-sensitive filters (red, green, blue blobs)
  - Gabor-like patterns (oriented gratings)

![Learned Filters](filters.png)

#### `activations.png` - Feature Map Progression
- Shows how an image is transformed through the network
- **What to look for:**
  - Early layers: edges and textures visible
  - Later layers: abstract, semantic activations
  - Spatial resolution decreases (32→16→8→4→2)

![Feature Activations](activations.png)

#### `gradcam.png` - Model Attention (Grad-CAM)
- Heatmaps showing where the model "looks" to make predictions
- **What to look for:**
  - Red regions = high importance
  - Should highlight the object, not background
  - Incorrect predictions often focus on wrong regions

![Grad-CAM Attention](gradcam.png)

#### `training_results.png` - Training Curves & GPU Metrics
- Shows accuracy, loss, learning rate, and GPU performance over time

![Training Results](training_results.png)

---

## Key Equations

### Learning Rate Scaling for Large Batches
```
LR_scaled = LR_base × √(batch_size / base_batch_size)
         = 0.1 × √(2048 / 128)
         = 0.1 × 4
         = 0.4
```

### Mixup Data Augmentation
```
x̃ = λ·xᵢ + (1-λ)·xⱼ
ỹ = λ·yᵢ + (1-λ)·yⱼ

where λ ~ Beta(α, α), α = 1.0
```

### Label Smoothing
```
y_smooth = (1 - ε)·y_onehot + ε/K

where ε = 0.1, K = 10 classes
```

### Cosine Annealing Learning Rate
```
LR(t) = LR_min + 0.5·(LR_max - LR_min)·(1 + cos(πt/T))
```

---

## Expected Results

| Metric | Target | Typical Result |
|--------|--------|----------------|
| **Test Accuracy** | 95%+ | 94-96% |
| **Training Time** | - | ~30-45 min (200 epochs) |
| **Peak VRAM** | >8GB | 8-12 GB |
| **Throughput** | >10k img/s | 15-25k img/s |
| **Peak Temperature** | <80°C | 50-65°C |
| **Peak Power** | <300W | 200-280W |

---

## Why Test Accuracy > Training Accuracy?

You may notice that **test accuracy is higher than training accuracy**. This is expected and actually a good sign!

### The Reason: Training is Artificially Harder

| Phase | What the Model Sees | Difficulty |
|-------|---------------------|------------|
| **Training** | Blended images (Mixup), cutout holes, heavy augmentation | Hard |
| **Testing** | Clean, unmodified images | Easy |

### Breakdown by Technique:

**1. Mixup (α=1.0)**
```
Training image = λ×image_A + (1-λ)×image_B
Training label = λ×label_A + (1-λ)×label_B

Example: 30% cat + 70% dog → model must predict [0.3, 0.7]
```
The model sees confusing blended images and must predict soft probability distributions.

**2. Cutout**
- Random 16×16 patches are masked to black during training
- Model must classify with missing information

**3. TrivialAugmentWide**
- Aggressive random transforms (rotation, color shifts, shear)
- Only applied during training

**4. Label Smoothing (ε=0.1)**
- Target becomes 0.9 instead of 1.0
- Even perfect predictions can't achieve 100% "accuracy"

### Why This is Good

| Scenario | What it Means |
|----------|---------------|
| Train Acc > Test Acc | **Overfitting** - model memorized training data |
| Train Acc ≈ Test Acc | Balanced, but possibly under-regularized |
| Train Acc < Test Acc | **Strong regularization** - generalizes well to clean data ✓ |

The gap between training and test accuracy shows that:
1. Regularization is preventing overfitting
2. The model learns robust features, not shortcuts
3. Performance on real (clean) images is excellent

---

## Output Files

| File | Description |
|------|-------------|
| `best_model.pth` | Trained model weights (best validation accuracy) |
| `training_results.png` | Training curves + GPU metrics over time |
| `filters.png` | Visualization of learned conv1 filters |
| `activations.png` | Feature maps through network layers |
| `gradcam.png` | Grad-CAM attention heatmaps |

---

## Running the Benchmark

```bash
# Ensure PyTorch with CUDA 12.8+ (Blackwell support)
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# Run training with live visualization
python3 train_classifier.py
```

---

## CIFAR-10 Dataset

- **10 classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Training images:** 50,000 (32x32 RGB)
- **Test images:** 10,000 (32x32 RGB)
- **Challenge:** Small images, requires good feature extraction

---

## References

- [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385)
- [Mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)
- [Cutout: Regularization by Removing Patches](https://arxiv.org/abs/1708.04552)
- [TrivialAugment](https://arxiv.org/abs/2103.10158)
- [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- [Large Batch Training of CNNs](https://arxiv.org/abs/1706.02677)
