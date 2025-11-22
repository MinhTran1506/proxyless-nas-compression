#!/bin/bash

echo "========================================="
echo "Phase 2: Multi-Stage Compression"
echo "========================================="

# Check prerequisites
if [ ! -f "checkpoints/nas/Model_NAS_best.pth" ]; then
    echo "❌ Baseline model not found!"
    echo "Please run Phase 1 first: bash scripts/run_phase1.sh"
    exit 1
fi

# Activate environment
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Set CPU threads
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo ""
echo "Running Multi-Stage Compression Pipeline"
echo "Stages: Profiling → Pruning → Distillation → Quantization"
echo "This will take approximately 3-4 hours"
echo ""

python3 phase2_compression/compression_pipeline.py

if [ $? -ne 0 ]; then
    echo "❌ Compression pipeline failed!"
    exit 1
fi

echo ""
echo "========================================="
echo "Phase 2 Complete!"
echo "========================================="
echo ""
echo "Outputs:"
echo "  - Pruned Model: checkpoints/pruned/model_pruned.pth"
echo "  - Distilled Model: checkpoints/distilled/model_distilled.pth"
echo "  - Final INT8 Model: checkpoints/quantized/Model_NAS_Final_INT8.pth"
echo "  - Compression Results: results/models/compression_results.json"
echo ""