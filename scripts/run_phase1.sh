#!/bin/bash

echo "========================================="
echo "Phase 1: NAS Research & Application"
echo "========================================="

# Activate environment
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Set CPU threads
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo ""
echo "[Step 1/2] Running ProxylessNAS Architecture Search..."
echo "This will take approximately 2-4 hours"
echo ""

python3 phase1_nas/proxylessnas_search.py

if [ $? -ne 0 ]; then
    echo "❌ Architecture search failed!"
    exit 1
fi

echo ""
echo "✓ Architecture search completed!"
echo ""

echo "[Step 2/2] Training Discovered Architecture..."
echo "This will take approximately 6-8 hours"
echo ""

python3 phase1_nas/train_searched_model.py \
    --arch results/architectures/discovered_architecture.json \
    --config config/nas_config.yaml

if [ $? -ne 0 ]; then
    echo "❌ Model training failed!"
    exit 1
fi

echo ""
echo "========================================="
echo "Phase 1 Complete!"
echo "========================================="
echo ""
echo "Outputs:"
echo "  - Architecture: results/architectures/discovered_architecture.json"
echo "  - Baseline Model: checkpoints/nas/Model_NAS_best.pth"
echo ""