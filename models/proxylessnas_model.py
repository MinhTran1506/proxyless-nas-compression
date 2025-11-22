"""
ProxylessNAS Model Definitions
Complete model architectures for different use cases
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from mobile_blocks import MBConvBlock, IdentityBlock, ConvBNReLU


class ProxylessNAS_CIFAR10(nn.Module):
    """
    ProxylessNAS architecture optimized for CIFAR-10
    """
    
    def __init__(self, num_classes=10, width_mult=1.0):
        super().__init__()
        
        self.num_classes = num_classes
        
        # First convolution
        first_channels = int(32 * width_mult)
        self.first_conv = ConvBNReLU(3, first_channels, kernel_size=3, stride=1)
        
        # Define stages
        self.stage_configs = [
            # (out_channels, num_blocks, stride, kernel_size, expansion)
            (16, 1, 1, 3, 3),    # Stage 1
            (24, 2, 2, 3, 6),    # Stage 2
            (40, 3, 2, 5, 6),    # Stage 3
            (80, 4, 2, 5, 6),    # Stage 4
            (112, 1, 1, 3, 6),   # Stage 5
        ]
        
        # Build stages
        self.stages = nn.ModuleList()
        in_channels = first_channels
        
        for out_channels, num_blocks, stride, kernel, expansion in self.stage_configs:
            out_channels = int(out_channels * width_mult)
            
            stage = []
            for i in range(num_blocks):
                s = stride if i == 0 else 1
                stage.append(
                    MBConvBlock(in_channels, out_channels, kernel, s, expansion)
                )
                in_channels = out_channels
            
            self.stages.append(nn.Sequential(*stage))
        
        # Last convolution
        last_channels = int(1280 * width_mult)
        self.last_conv = ConvBNReLU(in_channels, last_channels, kernel_size=1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(last_channels, num_classes)
        )
        
        self._initialize_weights()
    
    def forward(self, x):
        x = self.first_conv(x)
        
        for stage in self.stages:
            x = stage(x)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class ProxylessNAS_Mobile(nn.Module):
    """
    ProxylessNAS architecture optimized for mobile devices
    Lighter variant with reduced channels
    """
    
    def __init__(self, num_classes=10, width_mult=0.75):
        super().__init__()
        
        # Reduced width multiplier for mobile
        first_channels = max(16, int(32 * width_mult))
        self.first_conv = ConvBNReLU(3, first_channels, kernel_size=3, stride=1)
        
        # Mobile-optimized stages (smaller)
        self.stage_configs = [
            (16, 1, 1, 3, 3),
            (24, 2, 2, 3, 6),
            (32, 3, 2, 3, 6),
            (64, 3, 2, 5, 6),
            (96, 1, 1, 3, 6),
        ]
        
        # Build stages
        self.stages = nn.ModuleList()
        in_channels = first_channels
        
        for out_channels, num_blocks, stride, kernel, expansion in self.stage_configs:
            out_channels = max(16, int(out_channels * width_mult))
            
            stage = []
            for i in range(num_blocks):
                s = stride if i == 0 else 1
                stage.append(
                    MBConvBlock(in_channels, out_channels, kernel, s, expansion)
                )
                in_channels = out_channels
            
            self.stages.append(nn.Sequential(*stage))
        
        # Reduced last conv channels
        last_channels = max(512, int(1024 * width_mult))
        self.last_conv = ConvBNReLU(in_channels, last_channels, kernel_size=1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(last_channels, num_classes)
        )
        
        self._initialize_weights()
    
    def forward(self, x):
        x = self.first_conv(x)
        
        for stage in self.stages:
            x = stage(x)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class ProxylessNAS_GPU(nn.Module):
    """
    ProxylessNAS architecture optimized for GPU
    Larger variant with more channels
    """
    
    def __init__(self, num_classes=10, width_mult=1.4):
        super().__init__()
        
        first_channels = int(32 * width_mult)
        self.first_conv = ConvBNReLU(3, first_channels, kernel_size=3, stride=1)
        
        # GPU-optimized stages (larger)
        self.stage_configs = [
            (16, 1, 1, 3, 3),
            (24, 2, 2, 5, 6),
            (40, 4, 2, 5, 6),
            (80, 5, 2, 7, 6),
            (112, 2, 1, 5, 6),
        ]
        
        # Build stages
        self.stages = nn.ModuleList()
        in_channels = first_channels
        
        for out_channels, num_blocks, stride, kernel, expansion in self.stage_configs:
            out_channels = int(out_channels * width_mult)
            
            stage = []
            for i in range(num_blocks):
                s = stride if i == 0 else 1
                stage.append(
                    MBConvBlock(in_channels, out_channels, kernel, s, expansion)
                )
                in_channels = out_channels
            
            self.stages.append(nn.Sequential(*stage))
        
        last_channels = int(1280 * width_mult)
        self.last_conv = ConvBNReLU(in_channels, last_channels, kernel_size=1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(last_channels, num_classes)
        )
        
        self._initialize_weights()
    
    def forward(self, x):
        x = self.first_conv(x)
        
        for stage in self.stages:
            x = stage(x)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


def get_proxylessnas_model(variant='cifar10', num_classes=10):
    """
    Factory function to get ProxylessNAS variants
    
    Args:
        variant: Model variant ('cifar10', 'mobile', 'gpu')
        num_classes: Number of output classes
    
    Returns:
        ProxylessNAS model
    """
    if variant == 'cifar10':
        return ProxylessNAS_CIFAR10(num_classes)
    elif variant == 'mobile':
        return ProxylessNAS_Mobile(num_classes)
    elif variant == 'gpu':
        return ProxylessNAS_GPU(num_classes)
    else:
        raise ValueError(f"Unknown variant: {variant}")


if __name__ == '__main__':
    # Test models
    print("Testing ProxylessNAS models...")
    
    # CIFAR-10 variant
    model_cifar = ProxylessNAS_CIFAR10()
    x = torch.randn(2, 3, 32, 32)
    y = model_cifar(x)
    print(f"CIFAR-10 variant: Input {x.shape} → Output {y.shape}")
    print(f"Parameters: {sum(p.numel() for p in model_cifar.parameters()):,}")
    
    # Mobile variant
    model_mobile = ProxylessNAS_Mobile()
    y = model_mobile(x)
    print(f"\nMobile variant: Input {x.shape} → Output {y.shape}")
    print(f"Parameters: {sum(p.numel() for p in model_mobile.parameters()):,}")
    
    # GPU variant
    model_gpu = ProxylessNAS_GPU()
    y = model_gpu(x)
    print(f"\nGPU variant: Input {x.shape} → Output {y.shape}")
    print(f"Parameters: {sum(p.numel() for p in model_gpu.parameters()):,}")