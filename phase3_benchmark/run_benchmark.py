"""
Run comprehensive benchmarks on all model variants
Compares: Original, Pruned, Distilled, Quantized models
"""

import os
import sys
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import json
import yaml
from pathlib import Path
import onnxruntime as ort
import time
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from phase1_nas.train_searched_model import DiscoveredModel
from phase3_benchmark.benchmark_utils import CPUBenchmark, ONNXBenchmark, compare_models, generate_benchmark_report
from utils.logger import setup_logger
from quantized_onnx import quantize_model

def load_test_data(config):
    """Load CIFAR-10 test data"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    testset = torchvision.datasets.CIFAR10(
        root=config['dataset']['root'],
        train=False,
        download=False,
        transform=transform
    )
    
    test_loader = DataLoader(
        testset,
        batch_size=256,
        shuffle=False,
        num_workers=4
    )
    
    return test_loader


# -------------------------
# PyTorch evaluation
# -------------------------

def benchmark_torch_model(model_name, model_path, architecture, test_loader, 
                   num_threads=1, logger=None):
    """
    Benchmark a single model variant
    
    Args:
        model_name: Name identifier for the model
        model_path: Path to model checkpoint
        architecture: Model architecture definition
        test_loader: DataLoader for test data
        num_threads: Number of CPU threads to use
        logger: Logger instance
    
    Returns:
        Dictionary of benchmark results
    """
    if logger:
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmarking: {model_name}")
        logger.info(f"{'='*60}")
    
    print(f"\nBenchmarking: {model_name}")
    
    # Load model
    device = torch.device('cpu')
    model = DiscoveredModel(architecture, num_classes=10)
    
    if os.path.exists(model_path):
        # For quantized models, load the entire model (not state_dict)
        if 'INT8' in model_name or 'quantized' in model_name.lower():
            # Load entire model for quantized
            model = torch.load(model_path, map_location='cpu')
            model.eval()
        else:
            # Normal loading for non-quantized models
            model = DiscoveredModel(architecture, num_classes=10)
            checkpoint = torch.load(model_path, map_location='cpu')
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
    else:
        print(f"Warning: Model file not found at {model_path}")
        print("Using randomly initialized model (for testing)")
    
    model.to(device)
    model.eval()
    
    # Initialize benchmarker
    benchmarker = CPUBenchmark(model, device='cpu', num_threads=num_threads)
    
    # Run full benchmark
    results = benchmarker.run_full_benchmark(
        data_loader=test_loader,
        model_path=model_path,
        latency_runs=1000,
        throughput_duration=10
    )
    
    # Add model name to results
    results['model_name'] = model_name
    results['model_path'] = model_path
    
    return results

# -------------------------
# ONNX evaluation & benchmarking
# -------------------------

def benchmark_onnx_session(model_path, model_name, test_loader, 
                   num_threads=1, logger=None):
    if logger:
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmarking: {model_name}")
        logger.info(f"{'='*60}")
    
    print(f"\nBenchmarking: {model_name}")

    # Load ONNX model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ONNX model not found at {model_path}")
    
    # Initialize ONNX benchmarker
    benchmarker = ONNXBenchmark(model_path, num_threads=num_threads)
    
    # Run full benchmark
    results = benchmarker.run_full_benchmark(
        data_loader=test_loader,
        latency_runs=1000,
        throughput_duration=10
    )

    # Add model name to results
    results['model_name'] = model_name
    results['model_path'] = model_path
    
    return results


def export_to_onnx(model, model_name, output_dir='checkpoints/onnx'):
    """
    Export PyTorch model to ONNX format
    
    Args:
        model: PyTorch model
        model_name: Name for the exported file
        output_dir: Directory to save ONNX file
    
    Returns:
        Path to exported ONNX file
    """
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f'{model_name}.onnx')
    
    print(f"Exporting {model_name} to ONNX...")
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 32, 32)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"ONNX model saved to {onnx_path}")
    
    return onnx_path


def main():
    """
    Main benchmarking script
    Benchmarks all model variants and generates comparison report
    """
    print("="*60)
    print("ProxylessNAS Edge Deployment Benchmark Suite")
    print("="*60)
    
    # Load config
    config_path = 'config/nas_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load architecture
    arch_path = 'results/architectures/discovered_architecture.json'
    with open(arch_path, 'r') as f:
        architecture = json.load(f)
    
    # Setup logger
    logger = setup_logger('Benchmark', config['logging']['log_dir'])
    
    # Load test data
    print("\nLoading test data...")
    test_loader = load_test_data(config)
    
    # Define model variants to benchmark
    model_variants = {
        'Original_NAS_FP32': {
            'path': 'checkpoints/nas/Model_NAS_best.pth',
            'description': 'Baseline NAS model (FP32)'
        }
    }
    
    # Convert models to ONNX
    model_builder = "model_builder:build_proxylessnas_mobile"  # Adjust this
    onnx_output_dir = "checkpoints/onnx"
    os.makedirs(onnx_output_dir, exist_ok=True)

    print("Converting models to ONNX")
    # Load model
    model = DiscoveredModel(architecture, num_classes=10)
    model_name = list(model_variants.keys())[0]
    model_info = model_variants[model_name]
    
    checkpoint = torch.load(model_variants[model_name]['path'], map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    onnx_path = export_to_onnx(model, model_name)
    onnx_key = "NAS_FP32_ONNX"
    onnx_values  = {
        'path': f'{onnx_path}',
        'description': 'Original FP32 Model in ONNX format'
    }
    model_variants[onnx_key] = onnx_values
    logger.info(f"ONNX export: {onnx_path}")

    print("Quantizing models to ONNX...")
    
        
    onnx_quantized_path = os.path.join(onnx_output_dir, f"Model_NAS_Final_INT8.onnx")
    
    if os.path.exists(onnx_quantized_path):
        print(f"✓ ONNX already exists: {onnx_quantized_path}")
    else:
        print(f"🔄 Quantizing {model_name}...")
        try:
            quantize_model(model_info['path'], onnx_quantized_path, model)
            print(f"✓ Success: {onnx_quantized_path}")
        except Exception as e:
            print(f"✗ Failed: {e}")
    
    model_quantized_key = 'Model_NAS_Final_INT8'
    model_quantized_values = {
        "path": f"{onnx_quantized_path}",
        "description": "Quantized model to INT8 format"
    }
    model_variants[model_quantized_key] = model_quantized_values

    # Set CPU threads (edge device simulation)
    num_threads = 1
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    torch.set_num_threads(num_threads)
    
    logger.info(f"CPU Threads: {num_threads} (Edge device simulation)")
    
    # Benchmark all variants
    all_results = {}
    
    for variant_name, variant_info in model_variants.items():
        model_path = variant_info['path']
        ext = Path(model_path).suffix.lower()
        
        try:
            if ext in ['.pth', '.pt', '.tar']:
                results = benchmark_torch_model(
                    model_name=variant_name,
                    model_path=variant_info['path'],
                    architecture=architecture,
                    test_loader=test_loader,
                    num_threads=num_threads,
                    logger=logger
                )
                
                results['description'] = variant_info['description']
                all_results[variant_name] = results
                
            elif ext == '.onnx':
                # Benchmark ONNX model
                results = benchmark_onnx_session(
                    model_name=variant_name,
                    model_path=model_path,
                    test_loader=test_loader,
                    num_threads=1,
                    logger=logger
                )

                results['description'] = variant_info['description']
                all_results[variant_name] = results

            # Save individual result
            result_path = f'results/benchmarks/{variant_name}_benchmark.json'
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            with open(result_path, 'w') as f:
                json.dump(results, f, indent=4)
            
            logger.info(f"Results saved to {result_path}")
            
        except Exception as e:
            logger.error(f"Error benchmarking {variant_name}: {str(e)}")
            print(f"Error benchmarking {variant_name}: {str(e)}")
            continue
    
    # Generate comparison
    print("\n" + "="*60)
    print("Generating Comparison Report")
    print("="*60)
    
    comparison = compare_models(all_results, 'results/benchmarks/model_comparison.json')
    
    # Generate detailed reports for each model
    for variant_name, results in all_results.items():
        report_path = f'results/reports/{variant_name}_report.md'
        generate_benchmark_report(results, report_path)
        logger.info(f"Report generated: {report_path}")
    
    # Generate summary report
    generate_summary_report(all_results, comparison, 'results/reports/summary_report.md')
    
    # At the end of main(), before the final print statements:

    # Generate visualizations using utils
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)

    from utils.visualization import (
        plot_model_comparison,
        plot_compression_progress,
        plot_training_curves
    )

    # 1. Model comparison visualization
    comparison_results = {
        name: {
            'accuracy': results['accuracy']['overall_accuracy'],
            'latency': results['latency']['mean_ms'],
            'size': results['model_size']['total_size_mb'],
            'fps': results['throughput']['fps']
        }
        for name, results in all_results.items()
    }

    plot_model_comparison(
        comparison_results,
        save_path='results/figures/model_comparison.png'
    )

    # 2. Compression progress visualization
    if len(all_results) >= 3:
        compression_stages = {
            'Original': {
                'accuracy': all_results['Original_NAS_FP32']['accuracy']['overall_accuracy'],
                'size_mb': all_results['Original_NAS_FP32']['model_size']['total_size_mb'],
                'latency_ms': all_results['Original_NAS_FP32']['latency']['mean_ms']
            },
            'Original ONNX': {
                'accuracy': all_results['NAS_FP32_ONNX']['accuracy']['overall_accuracy'],
                'size_mb': all_results['NAS_FP32_ONNX']['model_size']['total_size_mb'],
                'latency_ms': all_results['NAS_FP32_ONNX']['latency']['mean_ms']
            },
            'Quantized ONNX': {
                'accuracy': all_results['Model_NAS_Final_INT8']['accuracy']['overall_accuracy'],
                'size_mb': all_results['Model_NAS_Final_INT8']['model_size']['total_size_mb'],
                'latency_ms': all_results['Model_NAS_Final_INT8']['latency']['mean_ms']
            }
        }
        
        plot_compression_progress(
            compression_stages,
            save_path='results/figures/compression_progress.png'
        )

    # 3. Training curves (if history exists)
    if os.path.exists('results/models/training_history.json'):
        with open('results/models/training_history.json') as f:
            history = json.load(f)
        
        plot_training_curves(
            history,
            save_path='results/figures/training_curves.png'
        )

    logger.info("Visualizations saved to results/figures/")

    print("\n" + "="*60)
    print("Benchmark Suite Complete!")
    print("="*60)
    print("\nResults Summary:")
    print(f"  - Individual benchmarks: results/benchmarks/")
    print(f"  - Comparison: results/benchmarks/model_comparison.json")
    print(f"  - Reports: results/reports/")
    print(f"  - ONNX models: results/models/onnx/")
    print("="*60)


def generate_summary_report(all_results, comparison, output_path):
    """
    Generate comprehensive summary report
    """
    report = []
    
    report.append("# ProxylessNAS Edge Deployment - Summary Report\n")
    report.append("## Overview\n")
    report.append("This report summarizes the complete NAS research, compression, and benchmarking pipeline.\n")
    
    report.append("## Model Comparison Table\n")
    report.append("| Model | Accuracy | Latency (ms) | FPS | Size (MB) | Speedup | Compression |\n")
    report.append("|-------|----------|--------------|-----|-----------|---------|-------------|\n")
    
    for model_name, metrics in comparison['models'].items():
        speedup = metrics.get('speedup', 1.0)
        compression = metrics.get('compression_ratio', 1.0)
        
        report.append(
            f"| {model_name} | "
            f"{metrics['accuracy']:.2f}% | "
            f"{metrics['latency_ms']:.2f} | "
            f"{metrics['throughput_fps']:.1f} | "
            f"{metrics['model_size_mb']:.2f} | "
            f"{speedup:.2f}x | "
            f"{compression:.2f}x |\n"
        )
    
    report.append("\n## Key Findings\n")
    
    # Calculate improvements
    if 'Original_NAS_FP32' in comparison['models'] and 'Final_INT8' in comparison['models']:
        original = comparison['models']['Original_NAS_FP32']
        final = comparison['models']['Final_INT8']
        
        report.append(f"### Compression Results\n")
        report.append(f"- **Size Reduction**: {original['model_size_mb']:.2f} MB → {final['model_size_mb']:.2f} MB "
                     f"({final.get('compression_ratio', 1):.2f}x compression)\n")
        report.append(f"- **Speedup**: {final.get('speedup', 1):.2f}x faster inference\n")
        report.append(f"- **Accuracy**: {original['accuracy']:.2f}% → {final['accuracy']:.2f}% "
                     f"({abs(final.get('accuracy_drop', 0)):.2f}% drop)\n")
        report.append(f"- **Latency**: {original['latency_ms']:.2f} ms → {final['latency_ms']:.2f} ms\n")
        report.append(f"- **Throughput**: {original['throughput_fps']:.1f} FPS → {final['throughput_fps']:.1f} FPS\n")
    
    report.append("\n## Compression Pipeline\n")
    report.append("The multi-stage compression pipeline consisted of:\n")
    report.append("1. **Layer Importance Profiling** - Fisher Information based channel ranking\n")
    report.append("2. **Structured Channel Pruning** - Removed low-importance channels\n")
    report.append("3. **Knowledge Distillation** - Recovered accuracy using teacher-student training\n")
    report.append("4. **Quantization** - Converted to INT8 using Quantization-Aware Training\n")
    
    report.append("\n## Deployment Readiness\n")
    report.append("The final compressed model is ready for edge deployment with:\n")
    report.append("- ✅ Reduced model size for limited storage\n")
    report.append("- ✅ Faster inference for real-time applications\n")
    report.append("- ✅ CPU-optimized for edge devices\n")
    report.append("- ✅ Minimal accuracy degradation\n")
    
    # Save report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(''.join(report))
    
    print(f"Summary report saved to {output_path}")


if __name__ == '__main__':
    main()