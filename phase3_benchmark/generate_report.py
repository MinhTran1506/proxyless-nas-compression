"""
Generate comprehensive benchmark reports
"""

import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np


def generate_markdown_report(benchmark_results, output_path='results/reports/benchmark_report.md'):
    """
    Generate markdown report from benchmark results
    
    Args:
        benchmark_results: Dictionary with benchmark data
        output_path: Path to save report
    """
    report_lines = []
    
    # Header
    report_lines.append("# Benchmark Report\n")
    report_lines.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append("---\n")
    
    # System Info
    if 'system_info' in benchmark_results:
        report_lines.append("## System Information\n")
        sys_info = benchmark_results['system_info']
        for key, value in sys_info.items():
            report_lines.append(f"- **{key.replace('_', ' ').title()}**: {value}")
        report_lines.append("\n")
    
    # Model Info
    if 'model_size' in benchmark_results:
        report_lines.append("## Model Information\n")
        size_info = benchmark_results['model_size']
        report_lines.append(f"- **Total Parameters**: {size_info.get('total_parameters', 0):,}")
        report_lines.append(f"- **Model Size**: {size_info.get('total_size_mb', 0):.2f} MB")
        report_lines.append("\n")
    
    # Accuracy
    if 'accuracy' in benchmark_results:
        report_lines.append("## Accuracy Metrics\n")
        acc_info = benchmark_results['accuracy']
        report_lines.append(f"- **Overall Accuracy**: {acc_info.get('overall_accuracy', 0):.2f}%")
        report_lines.append(f"- **Correct Predictions**: {acc_info.get('correct', 0)} / {acc_info.get('total', 0)}")
        
        if 'class_accuracies' in acc_info:
            report_lines.append("\n### Per-Class Accuracy\n")
            for class_name, acc in acc_info['class_accuracies'].items():
                report_lines.append(f"- **{class_name}**: {acc:.2f}%")
        report_lines.append("\n")
    
    # Latency
    if 'latency' in benchmark_results:
        report_lines.append("## Latency Metrics\n")
        lat_info = benchmark_results['latency']
        report_lines.append(f"- **Mean Latency**: {lat_info.get('mean_ms', 0):.2f} ms")
        report_lines.append(f"- **Median Latency**: {lat_info.get('median_ms', 0):.2f} ms")
        report_lines.append(f"- **95th Percentile**: {lat_info.get('p95_ms', 0):.2f} ms")
        report_lines.append(f"- **99th Percentile**: {lat_info.get('p99_ms', 0):.2f} ms")
        report_lines.append("\n")
    
    # Throughput
    if 'throughput' in benchmark_results:
        report_lines.append("## Throughput Metrics\n")
        thr_info = benchmark_results['throughput']
        report_lines.append(f"- **FPS**: {thr_info.get('fps', 0):.2f}")
        report_lines.append(f"- **Inferences/Second**: {thr_info.get('throughput_inferences_per_sec', 0):.2f}")
        report_lines.append("\n")
    
    # Save report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Report saved to {output_path}")


def create_comparison_plots(model_results, save_dir='results/figures'):
    """
    Create visualization plots comparing models
    
    Args:
        model_results: Dictionary of {model_name: results}
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    models = list(model_results.keys())
    
    # Extract metrics
    accuracies = [r['accuracy']['overall_accuracy'] for r in model_results.values()]
    latencies = [r['latency']['mean_ms'] for r in model_results.values()]
    sizes = [r['model_size']['total_size_mb'] for r in model_results.values()]
    fps = [r['throughput']['fps'] for r in model_results.values()]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy comparison
    axes[0, 0].bar(models, accuracies, color='steelblue')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].set_title('Model Accuracy Comparison')
    axes[0, 0].set_ylim([min(accuracies) - 2, 100])
    for i, v in enumerate(accuracies):
        axes[0, 0].text(i, v + 0.5, f'{v:.2f}%', ha='center')
    
    # Latency comparison
    axes[0, 1].bar(models, latencies, color='orange')
    axes[0, 1].set_ylabel('Latency (ms)')
    axes[0, 1].set_title('Inference Latency Comparison')
    for i, v in enumerate(latencies):
        axes[0, 1].text(i, v + 1, f'{v:.1f}ms', ha='center')
    
    # Model size comparison
    axes[1, 0].bar(models, sizes, color='green')
    axes[1, 0].set_ylabel('Size (MB)')
    axes[1, 0].set_title('Model Size Comparison')
    for i, v in enumerate(sizes):
        axes[1, 0].text(i, v + 0.2, f'{v:.2f}MB', ha='center')
    
    # FPS comparison
    axes[1, 1].bar(models, fps, color='red')
    axes[1, 1].set_ylabel('FPS')
    axes[1, 1].set_title('Throughput Comparison')
    for i, v in enumerate(fps):
        axes[1, 1].text(i, v + 1, f'{v:.1f}', ha='center')
    
    # Rotate x labels
    for ax in axes.flat:
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to {save_path}")
    plt.show()


def create_tradeoff_plot(model_results, save_path='results/figures/tradeoff.png'):
    """
    Create accuracy vs latency tradeoff plot
    """
    models = list(model_results.keys())
    accuracies = [r['accuracy']['overall_accuracy'] for r in model_results.values()]
    latencies = [r['latency']['mean_ms'] for r in model_results.values()]
    sizes = [r['model_size']['total_size_mb'] for r in model_results.values()]
    
    plt.figure(figsize=(10, 8))
    
    # Scatter plot with size as marker size
    scatter = plt.scatter(latencies, accuracies, s=[s*50 for s in sizes],
                         alpha=0.6, c=range(len(models)), cmap='viridis')
    
    # Add labels
    for i, model in enumerate(models):
        plt.annotate(model, (latencies[i], accuracies[i]),
                    xytext=(5, 5), textcoords='offset points')
    
    plt.xlabel('Latency (ms)')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy vs Latency Tradeoff\n(bubble size = model size)')
    plt.grid(True, alpha=0.3)
    plt.colorbar(scatter, label='Model Index')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Tradeoff plot saved to {save_path}")
    plt.show()


if __name__ == '__main__':
    print("Report Generation Module")