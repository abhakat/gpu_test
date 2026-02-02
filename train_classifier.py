#!/usr/bin/env python3
"""
GPU Performance Showcase - CIFAR-10 Image Classifier
Optimized for high accuracy (95%+) on RTX 5070 Ti
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import autoaugment
from torch.utils.data import DataLoader
import time
import subprocess
import threading
import sys
import math
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for live updates
import numpy as np

# CIFAR-10 class names
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# ==========================
# GPU Information
# ==========================
def print_gpu_info():
    print("=" * 60)
    print("GPU INFORMATION")
    print("=" * 60)
    if torch.cuda.is_available():
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    else:
        print("CUDA is not available!")
        sys.exit(1)
    print("=" * 60)
    print()

# ==========================
# Feature Visualization
# ==========================
class FeatureVisualizer:
    """Visualize CNN features, activations, and Grad-CAM"""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.activations = {}
        self.gradients = {}

        # Register hooks for feature extraction
        self._register_hooks()

    def _register_hooks(self):
        """Register forward/backward hooks to capture activations and gradients"""
        def get_activation(name):
            def hook(module, input, output):
                self.activations[name] = output.detach()
            return hook

        def get_gradient(name):
            def hook(module, grad_input, grad_output):
                self.gradients[name] = grad_output[0].detach()
            return hook

        # Hook into key layers
        self.model.conv1.register_forward_hook(get_activation('conv1'))
        self.model.layer1.register_forward_hook(get_activation('layer1'))
        self.model.layer2.register_forward_hook(get_activation('layer2'))
        self.model.layer3.register_forward_hook(get_activation('layer3'))
        self.model.layer4.register_forward_hook(get_activation('layer4'))
        self.model.layer4.register_full_backward_hook(get_gradient('layer4'))

    def visualize_filters(self, save_path='filters.png'):
        """Visualize the learned filters from the first conv layer"""
        filters = self.model.conv1.weight.data.cpu()
        n_filters = min(64, filters.shape[0])

        fig, axes = plt.subplots(8, 8, figsize=(12, 12))
        fig.suptitle('Learned Filters (Conv1 - 3x3 kernels)', fontsize=14, fontweight='bold')

        for i, ax in enumerate(axes.flat):
            if i < n_filters:
                # Get filter and normalize for visualization
                f = filters[i]
                # Convert from (C, H, W) to (H, W, C) and normalize
                f = f.permute(1, 2, 0)
                f = (f - f.min()) / (f.max() - f.min() + 1e-8)
                ax.imshow(f.numpy())
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Filters saved to: {save_path}")

    def visualize_activations(self, image, save_path='activations.png'):
        """Visualize feature map activations for a single image"""
        self.model.eval()

        # Forward pass
        with torch.no_grad():
            _ = self.model(image.unsqueeze(0).to(self.device))

        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle('Feature Map Activations Through Network Layers', fontsize=14, fontweight='bold')

        # Original image
        img_display = image.cpu().permute(1, 2, 0).numpy()
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())
        axes[0, 0].imshow(img_display)
        axes[0, 0].set_title('Input Image')
        axes[0, 0].axis('off')

        # Show activations from different layers
        layer_names = ['conv1', 'layer1', 'layer2', 'layer3', 'layer4']
        positions = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 0)]

        for (name, pos) in zip(layer_names, positions):
            act = self.activations[name][0]  # First image in batch
            # Average across channels to get single activation map
            act_mean = act.mean(dim=0).cpu().numpy()
            axes[pos].imshow(act_mean, cmap='viridis')
            axes[pos].set_title(f'{name}\n({act.shape[0]} channels, {act.shape[1]}x{act.shape[2]})')
            axes[pos].axis('off')

        # Show some individual channel activations from layer4
        act = self.activations['layer4'][0]
        for i, idx in enumerate([1, 2, 3, 4]):
            if idx < act.shape[0]:
                ax = axes[1, i + 1]
                ax.imshow(act[idx].cpu().numpy(), cmap='hot')
                ax.set_title(f'Layer4 Ch.{idx}')
                ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Activations saved to: {save_path}")

    def grad_cam(self, image, target_class=None):
        """Generate Grad-CAM heatmap for an image"""
        self.model.eval()

        image_tensor = image.unsqueeze(0).to(self.device)
        image_tensor.requires_grad = True

        # Forward pass
        output = self.model(image_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()

        # Get gradients and activations from layer4
        gradients = self.gradients['layer4']
        activations = self.activations['layer4']

        # Global average pooling of gradients
        weights = gradients.mean(dim=[2, 3], keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Resize to image size
        cam = F.interpolate(cam, size=(32, 32), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, target_class, output.softmax(dim=1)[0, target_class].item()

    def visualize_gradcam_grid(self, test_loader, n_images=16, save_path='gradcam.png'):
        """Visualize Grad-CAM for multiple test images"""
        self.model.eval()

        # Get some test images
        images, labels = next(iter(test_loader))
        images = images[:n_images]
        labels = labels[:n_images]

        n_cols = 4
        n_rows = n_images // n_cols

        fig, axes = plt.subplots(n_rows, n_cols * 2, figsize=(20, n_rows * 2.5))
        fig.suptitle('Grad-CAM: What the Model Focuses On', fontsize=14, fontweight='bold')

        for i in range(n_images):
            row = i // n_cols
            col = (i % n_cols) * 2

            image = images[i]
            true_label = labels[i].item()

            # Get Grad-CAM
            cam, pred_class, confidence = self.grad_cam(image, target_class=None)

            # Original image
            img_display = image.cpu().permute(1, 2, 0).numpy()
            img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())

            # Show original
            axes[row, col].imshow(img_display)
            axes[row, col].set_title(f'True: {CIFAR10_CLASSES[true_label]}', fontsize=9)
            axes[row, col].axis('off')

            # Overlay Grad-CAM
            axes[row, col + 1].imshow(img_display)
            axes[row, col + 1].imshow(cam, cmap='jet', alpha=0.5)
            correct = '✓' if pred_class == true_label else '✗'
            axes[row, col + 1].set_title(f'Pred: {CIFAR10_CLASSES[pred_class]} ({confidence:.0%}) {correct}', fontsize=9)
            axes[row, col + 1].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Grad-CAM saved to: {save_path}")

    def visualize_all(self, test_loader):
        """Generate all visualizations"""
        print("\n" + "=" * 60)
        print("GENERATING FEATURE VISUALIZATIONS")
        print("=" * 60)

        # Get a sample image
        images, labels = next(iter(test_loader))
        sample_image = images[0]

        self.visualize_filters('filters.png')
        self.visualize_activations(sample_image, 'activations.png')
        self.visualize_gradcam_grid(test_loader, n_images=16, save_path='gradcam.png')

        print("=" * 60)


# ==========================
# Cutout Augmentation
# ==========================
class Cutout:
    """Randomly mask out square regions of the image."""
    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = torch.ones((h, w), dtype=torch.float32)
        for _ in range(self.n_holes):
            y = torch.randint(h, (1,)).item()
            x = torch.randint(w, (1,)).item()
            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)
            mask[y1:y2, x1:x2] = 0
        return img * mask

# ==========================
# Mixup / CutMix
# ==========================
def mixup_data(x, y, alpha=1.0):
    """Apply mixup to a batch of data."""
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ==========================
# Live Visualization
# ==========================
class LivePlotter:
    def __init__(self):
        plt.ion()  # Interactive mode
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 8))
        self.fig.suptitle('RTX 5070 Ti Training Monitor - High Accuracy Config', fontsize=14, fontweight='bold')

        # Data storage
        self.train_losses = []
        self.test_losses = []
        self.train_accs = []
        self.test_accs = []
        self.gpu_utils = []
        self.gpu_mems = []
        self.gpu_temps = []
        self.gpu_powers = []
        self.throughputs = []
        self.lrs = []

        # Setup subplots
        self.ax_loss = self.axes[0, 0]
        self.ax_acc = self.axes[0, 1]
        self.ax_gpu = self.axes[0, 2]
        self.ax_mem = self.axes[1, 0]
        self.ax_temp_power = self.axes[1, 1]
        self.ax_throughput = self.axes[1, 2]

        self._setup_axes()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)

    def _setup_axes(self):
        self.ax_loss.set_title('Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True, alpha=0.3)

        self.ax_acc.set_title('Accuracy')
        self.ax_acc.set_xlabel('Epoch')
        self.ax_acc.set_ylabel('Accuracy (%)')
        self.ax_acc.grid(True, alpha=0.3)

        self.ax_gpu.set_title('GPU Utilization')
        self.ax_gpu.set_xlabel('Sample')
        self.ax_gpu.set_ylabel('Utilization (%)')
        self.ax_gpu.set_ylim(0, 100)
        self.ax_gpu.grid(True, alpha=0.3)

        self.ax_mem.set_title('GPU Memory')
        self.ax_mem.set_xlabel('Sample')
        self.ax_mem.set_ylabel('Memory (GB)')
        self.ax_mem.grid(True, alpha=0.3)

        self.ax_temp_power.set_title('Temperature & Power')
        self.ax_temp_power.set_xlabel('Sample')
        self.ax_temp_power.grid(True, alpha=0.3)

        self.ax_throughput.set_title('Throughput')
        self.ax_throughput.set_xlabel('Batch')
        self.ax_throughput.set_ylabel('Images/sec')
        self.ax_throughput.grid(True, alpha=0.3)

    def update_batch(self, gpu_util, gpu_mem, gpu_temp, gpu_power, throughput):
        self.gpu_utils.append(gpu_util)
        self.gpu_mems.append(gpu_mem / 1024)  # Convert to GB
        self.gpu_temps.append(gpu_temp)
        self.gpu_powers.append(gpu_power)
        self.throughputs.append(throughput)

        # Only keep last 200 samples for GPU metrics
        max_samples = 200

        # Update GPU utilization
        self.ax_gpu.clear()
        self.ax_gpu.set_title('GPU Utilization')
        self.ax_gpu.set_ylabel('Utilization (%)')
        self.ax_gpu.set_ylim(0, 100)
        self.ax_gpu.grid(True, alpha=0.3)
        data = self.gpu_utils[-max_samples:]
        self.ax_gpu.fill_between(range(len(data)), data, alpha=0.3, color='blue')
        self.ax_gpu.plot(data, color='blue', linewidth=1)
        if data:
            self.ax_gpu.axhline(y=sum(data)/len(data), color='red', linestyle='--', label=f'Avg: {sum(data)/len(data):.1f}%')
            self.ax_gpu.legend(loc='lower right')

        # Update memory
        self.ax_mem.clear()
        self.ax_mem.set_title('GPU Memory')
        self.ax_mem.set_ylabel('Memory (GB)')
        self.ax_mem.grid(True, alpha=0.3)
        data = self.gpu_mems[-max_samples:]
        self.ax_mem.fill_between(range(len(data)), data, alpha=0.3, color='green')
        self.ax_mem.plot(data, color='green', linewidth=1)
        if data:
            self.ax_mem.axhline(y=max(data), color='red', linestyle='--', label=f'Peak: {max(data):.1f} GB')
            self.ax_mem.legend(loc='lower right')

        # Update temp and power (dual axis)
        self.ax_temp_power.clear()
        self.ax_temp_power.set_title('Temperature & Power')
        self.ax_temp_power.grid(True, alpha=0.3)
        temp_data = self.gpu_temps[-max_samples:]
        power_data = self.gpu_powers[-max_samples:]

        color1 = 'tab:red'
        self.ax_temp_power.set_ylabel('Temp (°C)', color=color1)
        self.ax_temp_power.plot(temp_data, color=color1, linewidth=1, label='Temp')
        self.ax_temp_power.tick_params(axis='y', labelcolor=color1)
        self.ax_temp_power.set_ylim(30, 90)

        ax2 = self.ax_temp_power.twinx()
        color2 = 'tab:orange'
        ax2.set_ylabel('Power (W)', color=color2)
        ax2.plot(power_data, color=color2, linewidth=1, label='Power')
        ax2.tick_params(axis='y', labelcolor=color2)
        ax2.set_ylim(0, 350)

        # Update throughput
        self.ax_throughput.clear()
        self.ax_throughput.set_title('Throughput')
        self.ax_throughput.set_ylabel('Images/sec')
        self.ax_throughput.grid(True, alpha=0.3)
        data = self.throughputs[-max_samples:]
        self.ax_throughput.plot(data, color='purple', linewidth=1)
        if data:
            self.ax_throughput.axhline(y=sum(data)/len(data), color='red', linestyle='--', label=f'Avg: {sum(data)/len(data):.0f} img/s')
            self.ax_throughput.legend(loc='lower right')

        plt.tight_layout()
        plt.pause(0.01)

    def update_epoch(self, train_loss, test_loss, train_acc, test_acc, lr=None):
        self.train_losses.append(train_loss)
        self.test_losses.append(test_loss)
        self.train_accs.append(train_acc)
        self.test_accs.append(test_acc)
        if lr:
            self.lrs.append(lr)

        epochs = range(1, len(self.train_losses) + 1)

        # Update loss plot
        self.ax_loss.clear()
        self.ax_loss.set_title('Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True, alpha=0.3)
        self.ax_loss.plot(epochs, self.train_losses, 'b-', label='Train', linewidth=1)
        self.ax_loss.plot(epochs, self.test_losses, 'r-', label='Test', linewidth=1)
        self.ax_loss.legend()

        # Update accuracy plot
        self.ax_acc.clear()
        self.ax_acc.set_title(f'Accuracy (Best: {max(self.test_accs):.1f}%)')
        self.ax_acc.set_xlabel('Epoch')
        self.ax_acc.set_ylabel('Accuracy (%)')
        self.ax_acc.grid(True, alpha=0.3)
        self.ax_acc.plot(epochs, self.train_accs, 'b-', label='Train', linewidth=1)
        self.ax_acc.plot(epochs, self.test_accs, 'r-', label='Test', linewidth=1)
        self.ax_acc.axhline(y=95, color='green', linestyle='--', alpha=0.5, label='Target: 95%')
        self.ax_acc.legend()

        plt.tight_layout()
        plt.pause(0.1)

    def finish(self):
        plt.ioff()
        plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
        print("\nPlots saved to: training_results.png")


# ==========================
# GPU Monitor Thread
# ==========================
class GPUMonitor:
    def __init__(self):
        self.running = False
        self.thread = None
        self.max_memory = 0
        self.max_temp = 0
        self.max_power = 0

    def _monitor(self):
        while self.running:
            try:
                result = subprocess.run(
                    ['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                     '--format=csv,noheader,nounits'],
                    capture_output=True, text=True
                )
                if result.returncode == 0:
                    parts = result.stdout.strip().split(', ')
                    if len(parts) >= 4:
                        mem = float(parts[1])
                        temp = float(parts[2])
                        power = float(parts[3])
                        self.max_memory = max(self.max_memory, mem)
                        self.max_temp = max(self.max_temp, temp)
                        self.max_power = max(self.max_power, power)
            except:
                pass
            time.sleep(0.5)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

# ==========================
# Model Definition
# ==========================
def create_model():
    """Create a ResNet-18 model adapted for CIFAR-10 (32x32 images)"""
    model = torchvision.models.resnet18(weights=None)
    # Critical: Modify for CIFAR-10's 32x32 images
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # Remove maxpool to preserve spatial info
    model.fc = nn.Linear(512, 10)
    return model

# ==========================
# Data Loading
# ==========================
def get_data_loaders(batch_size=128):
    # CIFAR-10 normalization values
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Advanced augmentation pipeline for high accuracy
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        autoaugment.TrivialAugmentWide(),  # Modern augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        Cutout(n_holes=1, length=16),  # Cutout regularization
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    print("Loading CIFAR-10 dataset with advanced augmentation...")
    print("  - TrivialAugmentWide")
    print("  - Cutout (16x16)")
    print("  - Mixup (alpha=1.0)")

    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )

    # Optimized data loading for 12-core Ryzen 9
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=12, pin_memory=True, persistent_workers=True, prefetch_factor=4
    )
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=12, pin_memory=True, persistent_workers=True, prefetch_factor=4
    )

    return train_loader, test_loader

# ==========================
# Training Loop
# ==========================
def train_epoch(model, loader, criterion, optimizer, device, epoch, scaler, plotter=None, use_mixup=True, mixup_alpha=1.0):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()
    batch_times = []

    for batch_idx, (inputs, targets) in enumerate(loader):
        batch_start = time.time()

        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        # Apply Mixup with 50% probability
        if use_mixup and torch.rand(1).item() < 0.5:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, mixup_alpha)
            use_mixup_this_batch = True
        else:
            use_mixup_this_batch = False

        optimizer.zero_grad()

        # Mixed precision training
        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            if use_mixup_this_batch:
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        if use_mixup_this_batch:
            # For mixup, use original targets for accuracy calculation
            correct += (lam * predicted.eq(targets_a).sum().float() +
                       (1 - lam) * predicted.eq(targets_b).sum().float()).item()
        else:
            correct += predicted.eq(targets).sum().item()

        batch_time = time.time() - batch_start
        batch_times.append(batch_time)

        # Get current GPU stats and update visualization every 10 batches
        if (batch_idx + 1) % 10 == 0:
            avg_batch_time = sum(batch_times[-10:]) / len(batch_times[-10:])
            images_per_sec = inputs.size(0) / avg_batch_time

            gpu_util, gpu_mem, gpu_temp, gpu_power = 0, 0, 0, 0
            # Use torch.cuda for accurate memory tracking
            gpu_mem = torch.cuda.memory_allocated() / 1024 / 1024  # Convert to MiB
            try:
                result = subprocess.run(
                    ['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,temperature.gpu,power.draw',
                     '--format=csv,noheader,nounits'],
                    capture_output=True, text=True
                )
                if result.returncode == 0:
                    parts = result.stdout.strip().split(', ')
                    gpu_util = float(parts[0])
                    gpu_temp = float(parts[1])
                    gpu_power = float(parts[2])
            except:
                pass

            if plotter:
                plotter.update_batch(gpu_util, gpu_mem, gpu_temp, gpu_power, images_per_sec)

        # Progress update every 50 batches
        if (batch_idx + 1) % 50 == 0 or batch_idx == len(loader) - 1:
            avg_batch_time = sum(batch_times[-50:]) / min(len(batch_times), 50)
            images_per_sec = inputs.size(0) / avg_batch_time

            # Use torch.cuda for accurate memory, nvidia-smi for temp/power
            gpu_mem_val = torch.cuda.memory_allocated() / 1024 / 1024
            gpu_mem_str = f"{gpu_mem_val:.0f} MiB"
            gpu_util_str, gpu_temp_str = "N/A", "N/A"
            try:
                result = subprocess.run(
                    ['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,temperature.gpu',
                     '--format=csv,noheader,nounits'],
                    capture_output=True, text=True
                )
                if result.returncode == 0:
                    parts = result.stdout.strip().split(', ')
                    gpu_util_str = f"{parts[0]}%"
                    gpu_temp_str = f"{parts[1]}°C"
            except:
                pass

            print(f"  Batch {batch_idx+1:3d}/{len(loader)} | "
                  f"Loss: {running_loss/(batch_idx+1):.3f} | "
                  f"Acc: {100.*correct/total:.1f}% | "
                  f"Speed: {images_per_sec:.0f} img/s | "
                  f"GPU: {gpu_util_str} | Mem: {gpu_mem_str} | Temp: {gpu_temp_str}")

    epoch_time = time.time() - start_time
    return running_loss / len(loader), 100. * correct / total, epoch_time

# ==========================
# Evaluation
# ==========================
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    return running_loss / len(loader), 100. * correct / total

# ==========================
# Main Training
# ==========================
def main():
    print_gpu_info()

    # ==========================
    # HIGH ACCURACY CONFIGURATION
    # Target: 95%+ on CIFAR-10
    # ==========================
    EPOCHS = 200
    BATCH_SIZE = 2048  # Maximize GPU utilization (16GB VRAM can handle this easily)
    LEARNING_RATE = 0.4  # Scaled for large batch (sqrt scaling: 0.1 * sqrt(2048/128))
    WEIGHT_DECAY = 5e-4
    MOMENTUM = 0.9
    LABEL_SMOOTHING = 0.1
    MIXUP_ALPHA = 1.0
    USE_MIXUP = True
    WARMUP_EPOCHS = 10  # Longer warmup for large batch stability

    print("=" * 60)
    print("HIGH ACCURACY TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Weight Decay: {WEIGHT_DECAY}")
    print(f"  Momentum: {MOMENTUM} (Nesterov)")
    print(f"  Label Smoothing: {LABEL_SMOOTHING}")
    print(f"  Mixup Alpha: {MIXUP_ALPHA}")
    print(f"  Warmup Epochs: {WARMUP_EPOCHS}")
    print(f"  LR Schedule: Cosine Annealing with Warmup")
    print(f"  Augmentation: TrivialAugmentWide + Cutout + Mixup")
    print("=" * 60)
    print()

    # Setup
    device = torch.device('cuda')

    # Enable TF32 for faster training on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print("Loading data...")
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print()

    print("Creating model...")
    model = create_model().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ResNet-18 (modified for CIFAR-10)")
    print(f"Total parameters: {total_params:,}")
    print()

    # Loss with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # SGD with Nesterov momentum (best for CIFAR-10)
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True
    )

    # Warmup + Cosine Annealing scheduler
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS  # Linear warmup
        else:
            # Cosine annealing after warmup
            progress = (epoch - WARMUP_EPOCHS) / (EPOCHS - WARMUP_EPOCHS)
            return max(0.5 * (1 + math.cos(math.pi * progress)), 1e-6 / LEARNING_RATE)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda')

    # Start GPU monitor
    monitor = GPUMonitor()
    monitor.start()

    # Start live plotter
    print("Starting live visualization...")
    plotter = LivePlotter()

    # Training
    print("=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)

    total_start = time.time()
    best_acc = 0

    for epoch in range(EPOCHS):
        current_lr = scheduler.get_last_lr()[0]
        print(f"\nEpoch {epoch+1}/{EPOCHS} (LR: {current_lr:.6f})")
        print("-" * 60)

        train_loss, train_acc, epoch_time = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, scaler, plotter,
            use_mixup=USE_MIXUP, mixup_alpha=MIXUP_ALPHA
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        # Update epoch plots
        plotter.update_epoch(train_loss, test_loss, train_acc, test_acc, current_lr)

        scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  *** New best accuracy: {best_acc:.2f}% ***")

        print(f"\n  Summary: Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.1f}% | "
              f"Test Acc: {test_acc:.1f}% | Best: {best_acc:.1f}% | Time: {epoch_time:.1f}s")

    total_time = time.time() - total_start
    monitor.stop()
    plotter.finish()

    # Final Results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nPerformance Summary:")
    print(f"  Total training time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Average epoch time: {total_time/EPOCHS:.1f}s")
    print(f"  Best test accuracy: {best_acc:.2f}%")
    print(f"\nGPU Statistics (Peak):")
    print(f"  Max memory used: {monitor.max_memory:.0f} MiB")
    print(f"  Max temperature: {monitor.max_temp:.0f}°C")
    print(f"  Max power draw: {monitor.max_power:.0f}W")
    print(f"\nModel saved to: best_model.pth")
    print("=" * 60)

    # Generate feature visualizations
    print("\nGenerating feature visualizations...")
    visualizer = FeatureVisualizer(model, device)
    visualizer.visualize_all(test_loader)

    print("\n" + "=" * 60)
    print("ALL OUTPUTS")
    print("=" * 60)
    print("  - best_model.pth      : Trained model weights")
    print("  - training_results.png : Training curves & GPU stats")
    print("  - filters.png         : Learned conv filters")
    print("  - activations.png     : Feature map activations")
    print("  - gradcam.png         : Grad-CAM attention maps")
    print("=" * 60)

if __name__ == '__main__':
    main()
