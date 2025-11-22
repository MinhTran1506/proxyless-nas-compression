#!/bin/bash

echo "========================================="
echo "Phase 3: Benchmarking & Analysis"
echo "========================================="

# Check prerequisites
if [ ! -f "checkpoints/quantized/Model_NAS_Final_INT8.pth" ]; then
    echo "❌ Compressed model not found!"
    echo "Please run Phase 2 first: bash scripts/run_phase2.sh"
    exit 1
fi

# Activate environment
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Set CPU threads for edge simulation
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo ""
echo "Running Comprehensive Benchmarks"
echo "Measuring: Accuracy, Latency, Throughput, Model Size"
echo "This will take approximately 30 minutes"
echo ""

python3 phase3_benchmark/run_benchmark.py

if [ $? -ne 0 ]; then
    echo "❌ Benchmarking failed!"
    exit 1
fi

echo ""
echo "========================================="
echo "Phase 3 Complete!"
echo "========================================="
echo ""
echo "Outputs:"
echo "  - Benchmark Results: results/benchmarks/"
echo "  - Comparison Report: results/benchmarks/model_comparison.json"
echo "  - Summary Report: results/reports/summary_report.md"
echo "  - ONNX Models: results/models/onnx/"
echo ""
echo "View summary report:"
echo "  cat results/reports/summary_report.md"
echo ""