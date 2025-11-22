"""
Utility: Build discovered NAS model for inference / quantization / ONNX export.
"""

import json
import os
import torch.nn as nn
from pathlib import Path
import sys, os

# Import the model definition
from phase1_nas.train_searched_model import DiscoveredModel

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])

def build_discovered_model(arch_path="results/architectures/discovered_architecture.json",
                           num_classes=10):
    """
    Build a DiscoveredModel instance using the architecture JSON.
    This is used by quantization and ONNX export scripts.

    Args:
        arch_path: path to discovered_architecture.json
        num_classes: number of classes (CIFAR-10 = 10)

    Returns:
        nn.Module — an uninitialized model (weights loaded later)
    """

    # Convert relative paths to absolute
    arch_path = os.path.join(PROJECT_ROOT, arch_path)

    if not os.path.exists(arch_path):
        raise FileNotFoundError(f"Architecture JSON not found: {arch_path}")

    # Load architecture
    with open(arch_path, "r") as f:
        arch = json.load(f)

    # Build model
    model = DiscoveredModel(architecture=arch, num_classes=num_classes)

    return model
