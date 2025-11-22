#!/bin/bash

echo "========================================="
echo "ProxylessNAS Edge Deployment Setup"
echo "========================================="

# Create virtual environment
echo "Installing python3-venv"
sudo apt install python3.12-venv
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Create directory structure
echo "Creating directory structure..."
mkdir -p checkpoints/{nas,pruned,distilled,quantized}
mkdir -p results/{architectures,models,benchmarks,reports}
mkdir -p results/figures
mkdir -p logs
mkdir -p data/cifar10
mkdir -p scripts
# Download CIFAR-10 dataset
echo "Downloading CIFAR-10 dataset..."
python3 -c "
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

trainset = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True,
                                        download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data/cifar10', train=False,
                                       download=True, transform=transform)
print('CIFAR-10 dataset downloaded successfully!')
"

# Clone ProxylessNAS repository (for reference)
echo "Cloning ProxylessNAS repository..."
if [ ! -d "external/proxylessnas" ]; then
    mkdir -p external
    git clone https://github.com/mit-han-lab/proxylessnas.git external/proxylessnas
fi

# Set environment variables
echo "Setting environment variables..."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1

# Create .env file
cat > .env << EOF
# CPU Optimization Settings
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
TORCH_NUM_THREADS=1

# Project Paths
PROJECT_ROOT=$(pwd)
DATA_DIR=./data/cifar10
CHECKPOINT_DIR=./checkpoints
RESULTS_DIR=./results
LOG_DIR=./logs
EOF

# Make scripts executable
echo "Making scripts executable..."
chmod +x scripts/*.sh

echo ""
echo "========================================="
echo "Setup completed successfully!"
echo "========================================="
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To run the full pipeline, run:"
echo "  bash scripts/run_full_pipeline.sh"
echo ""