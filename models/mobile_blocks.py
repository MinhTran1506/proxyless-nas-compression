"""
Mobile Building Blocks for ProxylessNAS
Implements MobileNetV2-style inverted residual blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvBNReLU(nn.Sequential):
    """Convolution + BatchNorm + ReLU6"""
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 stride=1, groups=1, activation=True):
        padding = (kernel_size - 1) // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, 
                     padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class MBConvBlock(nn.Module):
    """
    Mobile Inverted Residual Bottleneck Block
    
    Args:
        in_channels: Input channels
        out_channels: Output channels
        kernel_size: Depthwise conv kernel size (3, 5, or 7)
        stride: Stride for depthwise conv
        expansion: Expansion ratio (3 or 6)
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 stride=1, expansion=6, se_ratio=0.25):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion = expansion
        self.kernel_size = kernel_size
        
        hidden_dim = int(in_channels * expansion)
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        layers = []
        
        # Expansion phase (Pointwise 1x1)
        if expansion != 1:
            layers.append(ConvBNReLU(in_channels, hidden_dim, kernel_size=1))
        
        # Depthwise convolution
        layers.append(
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=kernel_size,
                      stride=stride, groups=hidden_dim)
        )
        
        # Squeeze-and-Excitation
        if se_ratio > 0:
            se_channels = max(1, int(in_channels * se_ratio))
            layers.append(SEModule(hidden_dim, se_channels))
        
        # Projection phase (Pointwise 1x1, no activation)
        layers.append(
            ConvBNReLU(hidden_dim, out_channels, kernel_size=1, activation=False)
        )
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)
    
    def get_flops(self, input_size):
        """Calculate FLOPs for this block"""
        # Simplified FLOPs calculation
        flops = 0
        h, w = input_size, input_size
        
        # Expansion
        if self.expansion != 1:
            hidden = int(self.in_channels * self.expansion)
            flops += h * w * self.in_channels * hidden
        
        # Depthwise
        hidden = int(self.in_channels * self.expansion)
        kernel = self.kernel_size
        flops += h * w * hidden * kernel * kernel
        
        # Projection
        flops += h * w * hidden * self.out_channels
        
        return flops


class SEModule(nn.Module):
    """Squeeze-and-Excitation module"""
    def __init__(self, channels, reduction_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduction_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduction_channels, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class IdentityBlock(nn.Module):
    """Identity/Skip connection block"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # If dimensions don't match, use projection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        return self.shortcut(x)
    
    def get_flops(self, input_size):
        """Calculate FLOPs for identity"""
        if self.stride != 1 or self.in_channels != self.out_channels:
            return input_size * input_size * self.in_channels * self.out_channels
        return 0


class MixedBlock(nn.Module):
    """
    Mixed block for NAS - combines multiple candidate operations
    Uses Gumbel Softmax for differentiable selection
    """
    def __init__(self, in_channels, out_channels, stride, 
                 kernel_sizes=[3, 5, 7], expansions=[3, 6]):
        super().__init__()
        
        # Create candidate operations
        self.ops = nn.ModuleList()
        
        # Identity (skip connection)
        if stride == 1 and in_channels == out_channels:
            self.ops.append(IdentityBlock(in_channels, out_channels, stride))
        
        # MBConv blocks with different configurations
        for k in kernel_sizes:
            for e in expansions:
                self.ops.append(
                    MBConvBlock(in_channels, out_channels, k, stride, e)
                )
        
        # Architecture parameters (to be optimized)
        self.arch_params = nn.Parameter(torch.randn(len(self.ops)))
    
    def forward(self, x, temperature=1.0):
        """
        Forward with Gumbel Softmax sampling
        
        Args:
            x: Input tensor
            temperature: Temperature for Gumbel Softmax
        """
        # Get operation weights using Gumbel Softmax
        weights = F.gumbel_softmax(self.arch_params, tau=temperature, hard=False)
        
        # Weighted sum of operations
        output = sum(w * op(x) for w, op in zip(weights, self.ops))
        return output
    
    def get_selected_op(self):
        """Get the operation with highest weight"""
        idx = self.arch_params.argmax().item()
        return self.ops[idx]
    
    def get_expected_latency(self, input_size, latency_table):
        """Calculate expected latency based on architecture weights"""
        weights = F.softmax(self.arch_params, dim=0)
        expected_latency = 0
        
        for w, op in zip(weights, self.ops):
            # Get operation latency from lookup table
            op_latency = self._get_op_latency(op, input_size, latency_table)
            expected_latency += w * op_latency
        
        return expected_latency
    
    def _get_op_latency(self, op, input_size, latency_table):
        """Get operation latency from lookup table or estimate"""
        # Simplified latency estimation
        if isinstance(op, IdentityBlock):
            return 0.1  # Identity is very fast
        elif isinstance(op, MBConvBlock):
            # Estimate based on FLOPs
            flops = op.get_flops(input_size)
            return flops / 1e9 * 10  # Rough conversion to ms
        return 1.0


class ProxylessNASNetwork(nn.Module):
    """
    ProxylessNAS Network with mixed operations
    """
    def __init__(self, num_classes=10, input_size=32, 
                 width_mult=1.0, depth_mult=1.0):
        super().__init__()
        
        self.num_classes = num_classes
        self.input_size = input_size
        
        # First convolution
        first_channels = int(32 * width_mult)
        self.first_conv = ConvBNReLU(3, first_channels, kernel_size=3, stride=1)
        
        # Build stages
        self.stages = nn.ModuleList()
        
        # Stage configuration: (out_channels, num_blocks, stride)
        stage_configs = [
            (16, 1, 1),
            (24, 2, 2),
            (40, 3, 2),
            (80, 4, 2),
            (112, 1, 1),
        ]
        
        in_channels = first_channels
        current_size = input_size
        
        for out_channels, num_blocks, stride in stage_configs:
            out_channels = int(out_channels * width_mult)
            num_blocks = max(1, int(num_blocks * depth_mult))
            
            stage = []
            for i in range(num_blocks):
                s = stride if i == 0 else 1
                stage.append(
                    MixedBlock(in_channels, out_channels, s)
                )
                in_channels = out_channels
                if s == 2:
                    current_size = current_size // 2
            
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
    
    def forward(self, x, temperature=1.0):
        x = self.first_conv(x)
        
        for stage in self.stages:
            for block in stage:
                x = block(x, temperature)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        return x
    
    def get_arch_params(self):
        """Get all architecture parameters"""
        arch_params = []
        for stage in self.stages:
            for block in stage:
                if isinstance(block, MixedBlock):
                    arch_params.append(block.arch_params)
        return arch_params
    
    def get_expected_latency(self, latency_table=None):
        """Calculate expected network latency"""
        total_latency = 0
        current_size = self.input_size
        
        for stage in self.stages:
            for block in stage:
                if isinstance(block, MixedBlock):
                    latency = block.get_expected_latency(current_size, latency_table)
                    total_latency += latency
                if hasattr(block, 'stride') and block.stride == 2:
                    current_size = current_size // 2
        
        return total_latency
    
    def _initialize_weights(self):
        """Initialize network weights"""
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