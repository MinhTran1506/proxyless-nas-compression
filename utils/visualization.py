"""
Visualization utilities for the project
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import List, Dict
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_training_curves(history: List[Dict], save_path: str = None):
    """
    Plot training curves (loss and accuracy)
    
    Args:
        history: List of epoch dictionaries with train/val metrics
        save_path: Path to save figure
    """
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train_loss'] for h in history]
    val_loss = [h['val_loss'] for h in history]
    train_acc = [h['train_acc'] for h in history]
    val_acc = [h['val_acc'] for h in history]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(epochs, train_loss, label='Train Loss', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, val_loss, label='Val Loss', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_acc, label='Train Acc', linewidth=2, marker='o', markersize=4)
    ax2.plot(epochs, val_acc, label='Val Acc', linewidth=2, marker='s', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()


def plot_model_comparison(results: Dict, save_path: str = None):
    """
    Create comprehensive model comparison visualization
    
    Args:
        results: Dictionary of {model_name: metrics_dict}
        save_path: Path to save figure
    """
    models = list(results.keys())
    
    # Extract metrics
    metrics = {
        'Accuracy (%)': [r.get('accuracy', 0) for r in results.values()],
        'Latency (ms)': [r.get('latency', 0) for r in results.values()],
        'Size (MB)': [r.get('size', 0) for r in results.values()],
        'FPS': [r.get('fps', 0) for r in results.values()]
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    for idx, (metric_name, values) in enumerate(metrics.items()):
        ax = axes[idx]
        bars = ax.bar(models, values, color=colors[idx], alpha=0.7, edgecolor='black')
        
        ax.set_ylabel(metric_name)
        ax.set_title(f'{metric_name} Comparison')
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.show()


def plot_compression_progress(stages: Dict, save_path: str = None):
    """
    Visualize compression pipeline progress
    
    Args:
        stages: Dictionary with compression stages
        save_path: Path to save figure
    """
    stage_names = list(stages.keys())
    accuracies = [s['accuracy'] for s in stages.values()]
    sizes = [s['size_mb'] for s in stages.values()]
    latencies = [s['latency_ms'] for s in stages.values()]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    x = np.arange(len(stage_names))
    
    # Accuracy
    axes[0].plot(x, accuracies, marker='o', linewidth=2, markersize=8, color='steelblue')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stage_names, rotation=45, ha='right')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Accuracy Through Compression Pipeline')
    axes[0].grid(True, alpha=0.3)
    
    # Size
    axes[1].plot(x, sizes, marker='s', linewidth=2, markersize=8, color='green')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stage_names, rotation=45, ha='right')
    axes[1].set_ylabel('Model Size (MB)')
    axes[1].set_title('Size Reduction Through Pipeline')
    axes[1].grid(True, alpha=0.3)
    
    # Latency
    axes[2].plot(x, latencies, marker='^', linewidth=2, markersize=8, color='orange')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(stage_names, rotation=45, ha='right')
    axes[2].set_ylabel('Latency (ms)')
    axes[2].set_title('Latency Improvement Through Pipeline')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Compression progress plot saved to {save_path}")
    
    plt.show()


def plot_architecture_graph(architecture: Dict, save_path: str = None):
    """
    Visualize neural architecture as a graph
    
    Args:
        architecture: Architecture dictionary
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    stages = architecture.get('stages', [])
    
    y_positions = []
    labels = []
    colors = []
    
    current_y = 0
    
    # Add input
    y_positions.append(current_y)
    labels.append('Input\n(32x32x3)')
    colors.append('lightblue')
    current_y += 1
    
    # Add stages
    for stage_idx, stage in enumerate(stages):
        for block_idx, block in enumerate(stage):
            op_type = block.get('op_type', 'Unknown')
            kernel = block.get('kernel_size', '')
            expansion = block.get('expansion', '')
            
            label = f"Stage {stage_idx+1}, Block {block_idx+1}\n{op_type}"
            if kernel:
                label += f"\nK={kernel}x{kernel}"
            if expansion:
                label += f"\nE={expansion}"
            
            y_positions.append(current_y)
            labels.append(label)
            
            # Color by operation type
            if 'MBConv' in op_type:
                colors.append('lightgreen')
            elif 'Identity' in op_type:
                colors.append('lightyellow')
            else:
                colors.append('lightgray')
            
            current_y += 1
    
    # Add output
    y_positions.append(current_y)
    labels.append('Output\n(10 classes)')
    colors.append('lightcoral')
    
    # Plot
    for y, label, color in zip(y_positions, labels, colors):
        ax.add_patch(plt.Rectangle((0, y-0.4), 1, 0.8, 
                                   facecolor=color, edgecolor='black', linewidth=2))
        ax.text(0.5, y, label, ha='center', va='center', fontsize=8)
        
        # Add arrows
        if y < len(y_positions) - 1:
            ax.arrow(0.5, y+0.4, 0, 0.15, head_width=0.1, head_length=0.05, 
                    fc='black', ec='black')
    
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-1, current_y + 1)
    ax.axis('off')
    ax.set_title('Neural Architecture Visualization', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Architecture graph saved to {save_path}")
    
    plt.show()


def plot_feature_maps(model, input_tensor, layer_name=None, save_path=None):
    """
    Visualize feature maps from a specific layer
    
    Args:
        model: PyTorch model
        input_tensor: Input tensor
        layer_name: Name of layer to visualize
        save_path: Path to save figure
    """
    activations = {}
    
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hook
    for name, module in model.named_modules():
        if layer_name is None or name == layer_name:
            module.register_forward_hook(get_activation(name))
            if layer_name:
                break
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        _ = model(input_tensor)
    
    # Plot feature maps
    if activations:
        name, activation = list(activations.items())[0]
        activation = activation[0].cpu()  # First sample
        
        num_channels = min(16, activation.shape[0])
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.flatten()
        
        for idx in range(num_channels):
            axes[idx].imshow(activation[idx], cmap='viridis')
            axes[idx].axis('off')
            axes[idx].set_title(f'Channel {idx}')
        
        plt.suptitle(f'Feature Maps: {name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature maps saved to {save_path}")
        
        plt.show()


if __name__ == '__main__':
    print("Visualization utilities module")