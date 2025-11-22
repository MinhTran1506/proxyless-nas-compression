#!/bin/bash

echo "========================================="
echo "ProxylessNAS Full Pipeline Execution"
echo "========================================="

# Activate virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
    echo "✓ Virtual environment activated"
fi

# Set CPU optimization
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
echo "✓ CPU threads set to 1 (edge simulation)"

# Create necessary directories
mkdir -p checkpoints/{nas,pruned,distilled,quantized}
mkdir -p results/{architectures,models,benchmarks,reports,figures}
mkdir -p logs

echo ""
echo "========================================="
echo "Phase 1: NAS Research & Application"
echo "========================================="

# Step 1.1: Run NAS architecture search
echo "[1/3] Running ProxylessNAS architecture search..."
python3 phase1_nas/proxylessnas_search.py
if [ $? -ne 0 ]; then
    echo "❌ NAS search failed!"
    exit 1
fi
echo "✓ Architecture search completed"

# Step 1.2: Train discovered architecture
echo ""
echo "[2/3] Training discovered architecture..."
python3 phase1_nas/train_searched_model.py \
    --arch results/architectures/discovered_architecture.json \
    --config config/nas_config.yaml
if [ $? -ne 0 ]; then
    echo "❌ Model training failed!"
    exit 1
fi
echo "✓ Baseline model (Model_NAS) trained"

echo ""
echo "========================================="
echo "Phase 2: Multi-Stage Compression"
echo "========================================="

# Run compression pipeline
echo "[3/3] Running multi-stage compression pipeline..."
python3 phase2_compression/compression_pipeline.py
if [ $? -ne 0 ]; then
    echo "❌ Compression pipeline failed!"
    exit 1
fi
echo "✓ Compression completed (Model_NAS_Final_INT8)"

echo ""
echo "========================================="
echo "Phase 3: Benchmarking & Analysis"
echo "========================================="

# Run comprehensive benchmarks
echo "Running comprehensive benchmarks..."
python3 phase3_benchmark/run_benchmark.py
if [ $? -ne 0 ]; then
    echo "❌ Benchmarking failed!"
    exit 1
fi
echo "✓ Benchmarking completed"

echo ""
echo "========================================="
echo "Pipeline Execution Complete!"
echo "========================================="
echo ""
echo "Results Summary:"
echo "  📁 Architectures: results/architectures/"
echo "  📁 Models: checkpoints/"
echo "  📁 Benchmarks: results/benchmarks/"
echo "  📁 Reports: results/reports/"
echo "  📁 Logs: logs/"
echo ""
echo "Key Outputs:"
echo "  ✓ Model_NAS (baseline): checkpoints/nas/Model_NAS_best.pth"
echo "  ✓ Model_NAS_Final_INT8: checkpoints/quantized/Model_NAS_Final_INT8.pth"
echo "  ✓ Comparison report: results/reports/summary_report.md"
echo "  ✓ ONNX models: results/models/onnx/"
echo ""
echo "Next Steps:"
echo "  1. Review summary report: cat results/reports/summary_report.md"
echo "  2. Check benchmark comparison: cat results/benchmarks/model_comparison.json"
echo "  3. Deploy ONNX model for inference"
echo ""
echo "========================================="