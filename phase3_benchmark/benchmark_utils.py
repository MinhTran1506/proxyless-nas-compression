"""
Comprehensive benchmarking utilities for edge deployment
Measures: Accuracy, Latency, Throughput, Model Size
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import time
import json
from pathlib import Path
from tqdm import tqdm
import psutil
import platform

sys.path.append(str(Path(__file__).parent.parent))


class CPUBenchmark:
    """
    CPU-only benchmarking to simulate edge device constraints
    """
    
    def __init__(self, model, device='cpu', num_threads=1):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        
        # Set CPU threading
        torch.set_num_threads(num_threads)
        os.environ['OMP_NUM_THREADS'] = str(num_threads)
        os.environ['MKL_NUM_THREADS'] = str(num_threads)
        
        self.num_threads = num_threads
        
        # Get system info
        self.system_info = self.get_system_info()
    
    def get_system_info(self):
        """Get system information"""
        return {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(logical=False),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'cpu_freq': psutil.cpu_freq().current if psutil.cpu_freq() else 'N/A',
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__
        }
    
    def measure_latency(self, input_size=(1, 3, 32, 32), num_runs=1000, warmup=100):
        """
        Measure inference latency
        
        Args:
            input_size: Input tensor size (batch, channels, height, width)
            num_runs: Number of inference runs
            warmup: Number of warmup runs
        
        Returns:
            dict with latency statistics
        """
        print(f"Measuring latency ({num_runs} runs, {warmup} warmup)...")
        
        # Create dummy input
        dummy_input = torch.randn(input_size).to(self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(dummy_input)
        
        # Measure
        latencies = []
        with torch.no_grad():
            for _ in tqdm(range(num_runs), desc="Latency measurement"):
                start_time = time.perf_counter()
                _ = self.model(dummy_input)
                end_time = time.perf_counter()
                
                latency_ms = (end_time - start_time) * 1000
                latencies.append(latency_ms)
        
        # Statistics
        latencies = np.array(latencies)
        
        return {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'num_runs': num_runs
        }
    
    def measure_throughput(self, input_size=(1, 3, 32, 32), duration_sec=10):
        """
        Measure throughput (images per second)
        
        Args:
            input_size: Input tensor size
            duration_sec: How long to run the test
        
        Returns:
            dict with throughput statistics
        """
        print(f"Measuring throughput ({duration_sec} seconds)...")
        
        dummy_input = torch.randn(input_size).to(self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(50):
                _ = self.model(dummy_input)
        
        # Measure
        num_inferences = 0
        start_time = time.perf_counter()
        end_time = start_time + duration_sec
        
        with torch.no_grad():
            while time.perf_counter() < end_time:
                _ = self.model(dummy_input)
                num_inferences += 1
        
        actual_duration = time.perf_counter() - start_time
        throughput = num_inferences / actual_duration
        fps = throughput * input_size[0]  # Account for batch size
        
        return {
            'throughput_images_per_sec': float(throughput),
            'fps': float(fps),
            'total_inferences': num_inferences,
            'duration_sec': float(actual_duration),
            'latency_ms': 1000.0 / throughput
        }
    
    def measure_model_size(self, model_path=None):
        """
        Measure model size
        
        Args:
            model_path: Path to saved model file
        
        Returns:
            dict with size information
        """
        print("Measuring model size...")
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # Estimate memory size
        param_size_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024**2)
        buffer_size_mb = sum(b.numel() * b.element_size() for b in self.model.buffers()) / (1024**2)
        total_size_mb = param_size_mb + buffer_size_mb
        
        size_info = {
            'total_parameters': int(total_params),
            'trainable_parameters': int(trainable_params),
            'parameter_size_mb': float(param_size_mb),
            'buffer_size_mb': float(buffer_size_mb),
            'total_size_mb': float(total_size_mb)
        }
        
        # File size if path provided
        if model_path and os.path.exists(model_path):
            file_size_mb = os.path.getsize(model_path) / (1024**2)
            size_info['file_size_mb'] = float(file_size_mb)
        
        return size_info
    
    def measure_accuracy(self, data_loader):
        """
        Measure model accuracy on test set
        
        Args:
            data_loader: PyTorch DataLoader for test data
        
        Returns:
            dict with accuracy metrics
        """
        print("Measuring accuracy...")
        
        self.model.eval()
        correct = 0
        total = 0
        class_correct = [0] * 10  # CIFAR-10 has 10 classes
        class_total = [0] * 10
        
        with torch.no_grad():
            for inputs, targets in tqdm(data_loader, desc="Accuracy measurement"):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                # Per-class accuracy
                for i in range(targets.size(0)):
                    label = targets[i].item()
                    class_correct[label] += (predicted[i] == targets[i]).item()
                    class_total[label] += 1
        
        # Overall accuracy
        accuracy = 100.0 * correct / total
        
        # Per-class accuracy
        class_accuracies = {}
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        for i, name in enumerate(class_names):
            if class_total[i] > 0:
                class_accuracies[name] = 100.0 * class_correct[i] / class_total[i]
        
        return {
            'overall_accuracy': float(accuracy),
            'correct': int(correct),
            'total': int(total),
            'class_accuracies': class_accuracies
        }
    
    def run_full_benchmark(self, data_loader, model_path=None, 
                          latency_runs=1000, throughput_duration=10):
        """
        Run complete benchmark suite
        
        Returns:
            dict with all benchmark results
        """
        print("="*60)
        print("Running Full CPU Benchmark")
        print("="*60)
        
        results = {
            'system_info': self.system_info,
            'num_threads': self.num_threads
        }
        
        # 1. Model Size
        print("\n[1/4] Model Size")
        results['model_size'] = self.measure_model_size(model_path)
        
        # 2. Accuracy
        print("\n[2/4] Accuracy")
        results['accuracy'] = self.measure_accuracy(data_loader)
        
        # 3. Latency
        print("\n[3/4] Latency")
        results['latency'] = self.measure_latency(num_runs=latency_runs)
        
        # 4. Throughput
        print("\n[4/4] Throughput")
        results['throughput'] = self.measure_throughput(duration_sec=throughput_duration)
        
        print("\n" + "="*60)
        print("Benchmark Complete!")
        print(f"Accuracy: {results['accuracy']['overall_accuracy']:.2f}%")
        print(f"Latency (mean): {results['latency']['mean_ms']:.2f} ms")
        print(f"Throughput: {results['throughput']['fps']:.2f} FPS")
        print(f"Model Size: {results['model_size']['total_size_mb']:.2f} MB")
        print("="*60)
        
        return results


class ONNXBenchmark:
    """
    Benchmark ONNX models using ONNX Runtime
    """
    
    def __init__(self, onnx_path, num_threads=1):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("Please install onnxruntime: pip install onnxruntime")
        
        # Set threading
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = num_threads
        
        # Create inference session
        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=session_options,
            providers=['CPUExecutionProvider']
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.onnx_path = onnx_path
        
        # Get system info
        self.system_info = self.get_system_info()
        self.num_threads = num_threads
    
    def get_system_info(self):
        """Get system information"""
        return {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(logical=False),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'cpu_freq': psutil.cpu_freq().current if psutil.cpu_freq() else 'N/A',
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__
        }
    
    def measure_latency(self, input_size=(1, 3, 32, 32), num_runs=1000, warmup=100):
        """Measure ONNX inference latency"""
        print(f"Measuring ONNX latency ({num_runs} runs, {warmup} warmup)...")
        
        dummy_input = np.random.randn(*input_size).astype(np.float32)
        
        # Warmup
        for _ in range(warmup):
            _ = self.session.run([self.output_name], {self.input_name: dummy_input})
        
        # Measure
        latencies = []
        for _ in tqdm(range(num_runs), desc="ONNX latency"):
            start_time = time.perf_counter()
            _ = self.session.run([self.output_name], {self.input_name: dummy_input})
            end_time = time.perf_counter()
            
            latencies.append((end_time - start_time) * 1000)
        
        latencies = np.array(latencies)
        
        return {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'num_runs': num_runs
        }
    
    def measure_throughput(self, input_size=(1, 3, 32, 32), duration_sec=10):
        """
        Measure ONNX throughput (images per second)
        """
        print(f"Measuring ONNX throughput ({duration_sec} seconds)...")
        
        dummy_input = np.random.randn(*input_size).astype(np.float32)
        
        # Warmup
        for _ in range(50):
            _ = self.session.run([self.output_name], {self.input_name: dummy_input})
        
        # Measure
        num_inferences = 0
        start_time = time.perf_counter()
        end_time = start_time + duration_sec
        
        while time.perf_counter() < end_time:
            _ = self.session.run([self.output_name], {self.input_name: dummy_input})
            num_inferences += 1
        
        actual_duration = time.perf_counter() - start_time
        throughput = num_inferences / actual_duration
        fps = throughput * input_size[0]  # Account for batch size
        
        return {
            'throughput_images_per_sec': float(throughput),
            'fps': float(fps),
            'total_inferences': num_inferences,
            'duration_sec': float(actual_duration),
            'latency_ms': 1000.0 / throughput
        }
    
    def measure_model_size(self):
        """
        Measure ONNX model file size
        """
        print("Measuring ONNX model size...")
        
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        
        file_size_mb = os.path.getsize(self.onnx_path) / (1024**2)
        
        return {
            'file_size_mb': float(file_size_mb),
            'total_parameters': 'N/A',  # ONNX doesn't easily provide parameter count
            'trainable_parameters': 'N/A',
            'parameter_size_mb': 'N/A',
            'buffer_size_mb': 'N/A',
            'total_size_mb': float(file_size_mb)
        }
    
    def measure_accuracy(self, data_loader):
        """
        Measure ONNX model accuracy on test set
        """
        print("Measuring ONNX accuracy...")
        
        correct = 0
        total = 0
        class_correct = [0] * 10  # CIFAR-10 has 10 classes
        class_total = [0] * 10
        
        for inputs, targets in tqdm(data_loader, desc="ONNX accuracy measurement"):
            # Convert to numpy
            inp = inputs.numpy().astype(np.float32)
            labels = targets.numpy()
            
            # Run inference
            outputs = self.session.run([self.output_name], {self.input_name: inp})
            logits = outputs[0]
            preds = np.argmax(logits, axis=1)
            
            total += labels.shape[0]
            correct += (preds == labels).sum()
            
            # Per-class accuracy
            for i in range(labels.shape[0]):
                label = labels[i]
                class_correct[label] += (preds[i] == labels[i])
                class_total[label] += 1
        
        # Overall accuracy
        accuracy = 100.0 * correct / total
        
        # Per-class accuracy
        class_accuracies = {}
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        for i, name in enumerate(class_names):
            if class_total[i] > 0:
                class_accuracies[name] = 100.0 * class_correct[i] / class_total[i]
        
        return {
            'overall_accuracy': float(accuracy),
            'correct': int(correct),
            'total': int(total),
            'class_accuracies': class_accuracies
        }
    
    def run_full_benchmark(self, data_loader, latency_runs=1000, throughput_duration=10):
        """
        Run complete ONNX benchmark suite
        """
        print("="*60)
        print("Running Full ONNX Benchmark")
        print("="*60)
        
        results = {
            'system_info': self.system_info,
            'num_threads': self.num_threads
        }
        
        # 1. Model Size
        print("\n[1/4] Model Size")
        results['model_size'] = self.measure_model_size()
        
        # 2. Accuracy
        print("\n[2/4] Accuracy")
        results['accuracy'] = self.measure_accuracy(data_loader)
        
        # 3. Latency
        print("\n[3/4] Latency")
        results['latency'] = self.measure_latency(num_runs=latency_runs)
        
        # 4. Throughput
        print("\n[4/4] Throughput")
        results['throughput'] = self.measure_throughput(duration_sec=throughput_duration)
        
        print("\n" + "="*60)
        print("ONNX Benchmark Complete!")
        print(f"Accuracy: {results['accuracy']['overall_accuracy']:.2f}%")
        print(f"Latency (mean): {results['latency']['mean_ms']:.2f} ms")
        print(f"Throughput: {results['throughput']['fps']:.2f} FPS")
        print(f"Model Size: {results['model_size']['file_size_mb']:.2f} MB")
        print("="*60)
        
        return results


def create_onnx_session(onnx_path, providers=None, intra_op_num_threads=1, inter_op_num_threads=1):
    """
    Create ONNX Runtime session with optimized settings
    
    Args:
        onnx_path: Path to ONNX model file
        providers: Execution providers (default: CPU)
        intra_op_num_threads: Number of threads for intra-op parallelism
        inter_op_num_threads: Number of threads for inter-op parallelism
    
    Returns:
        ONNX Runtime InferenceSession
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("Please install onnxruntime: pip install onnxruntime")
    
    if providers is None:
        providers = ['CPUExecutionProvider']

    # Create the session options
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = intra_op_num_threads
    sess_opts.inter_op_num_threads = inter_op_num_threads
    
    # Enable graph optimization level
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # Create session
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
    return sess


def eval_onnx_accuracy(session, loader):
    """
    Evaluate ONNX model accuracy
    
    Args:
        session: ONNX Runtime InferenceSession
        loader: DataLoader for test data
    
    Returns:
        Accuracy percentage
    """
    input_name = session.get_inputs()[0].name
    total = 0
    correct = 0
    for imgs, labels in loader:
        # batch to numpy (float32, normalized)
        inp = imgs.numpy()
        outputs = session.run(None, {input_name: inp})
        logits = outputs[0]
        preds = np.argmax(logits, axis=1)
        correct += (preds == labels.numpy()).sum()
        total += labels.size(0)
    return 100.0 * correct / total


def benchmark_onnx_session(session, input_shape=(1, 3, 32, 32), runs=500, warmup=10):
    """
    Quick benchmark for ONNX session
    
    Args:
        session: ONNX Runtime InferenceSession
        input_shape: Input tensor shape
        runs: Number of inference runs
        warmup: Number of warmup runs
    
    Returns:
        tuple: (mean_latency_ms, std_latency_ms, fps)
    """
    input_name = session.get_inputs()[0].name
    dummy = np.random.randn(*input_shape).astype(np.float32)
    
    # warmup
    for _ in range(warmup):
        session.run(None, {input_name: dummy})
    
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    
    lat = np.array(latencies)
    return lat.mean(), lat.std(), (1000.0 / lat.mean())



def compare_models(results_dict, output_path='results/benchmarks/comparison.json'):
    """
    Compare multiple model benchmarks
    
    Args:
        results_dict: Dictionary of {model_name: benchmark_results}
        output_path: Path to save comparison
    """
    print("\n" + "="*60)
    print("Model Comparison")
    print("="*60)
    
    # Create comparison table
    comparison = {
        'models': {}
    }
    
    for model_name, results in results_dict.items():
        model_type = results.get('model_type', 'pytorch')
        
        comparison['models'][model_name] = {
            'accuracy': results['accuracy']['overall_accuracy'],
            'latency_ms': results['latency']['mean_ms'],
            'throughput_fps': results['throughput']['fps'],
            'model_size_mb': results['model_size']['total_size_mb'],
            'parameters': results['model_size'].get('total_parameters', 'N/A'),
            'model_type': model_type
        }
    
    # Calculate speedup and compression ratios
    baseline_key = None
    for model_name in comparison['models']:
        if 'original' in model_name.lower() or baseline_key is None:
            baseline_key = model_name
    
    if baseline_key:
        baseline = comparison['models'][baseline_key]
        
        for model_name in comparison['models']:
            if model_name != baseline_key:
                model = comparison['models'][model_name]
                
                if model['latency_ms'] > 0:
                    model['speedup'] = baseline['latency_ms'] / model['latency_ms']
                else:
                    model['speedup'] = float('inf')
                
                if model['model_size_mb'] > 0:
                    model['compression_ratio'] = baseline['model_size_mb'] / model['model_size_mb']
                else:
                    model['compression_ratio'] = float('inf')
                
                model['accuracy_drop'] = baseline['accuracy'] - model['accuracy']
    
    # Save comparison
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(comparison, f, indent=4)
    
    # Print table
    print("\n{:<20} {:>8} {:>10} {:>12} {:>10} {:>12} {:>8}".format(
        "Model", "Type", "Accuracy", "Latency(ms)", "FPS", "Size(MB)", "Speedup"
    ))
    print("-" * 90)
    
    for model_name, metrics in comparison['models'].items():
        speedup = metrics.get('speedup', 1.0)
        model_type = metrics.get('model_type', 'pytorch')[:6]  # truncate for display
        
        params_display = metrics['parameters']
        if params_display != 'N/A':
            if params_display > 1e6:
                params_display = f"{params_display/1e6:.1f}M"
            elif params_display > 1e3:
                params_display = f"{params_display/1e3:.1f}K"
        
        print("{:<20} {:>8} {:>9.2f}% {:>11.2f} {:>10.1f} {:>11.2f} {:>9.2f}x".format(
            model_name,
            model_type.upper(),
            metrics['accuracy'],
            metrics['latency_ms'],
            metrics['throughput_fps'],
            metrics['model_size_mb'],
            speedup
        ))
    
    print("="*90)
    
    return comparison


def generate_benchmark_report(results, output_path='results/reports/benchmark_report.md'):
    """
    Generate markdown report from benchmark results
    """
    report = []
    
    report.append("# ProxylessNAS Edge Deployment Benchmark Report\n")
    report.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Model Info
    report.append("## Model Information\n")
    report.append(f"- **Model Name**: {results.get('model_name', 'N/A')}")
    report.append(f"- **Model Type**: {results.get('model_type', 'PyTorch').upper()}")
    report.append(f"- **Model Path**: {results.get('model_path', 'N/A')}\n")
    
    # System Info
    report.append("## System Information\n")
    sys_info = results.get('system_info', {})
    report.append(f"- **Platform**: {sys_info.get('platform', 'N/A')}")
    report.append(f"- **Processor**: {sys_info.get('processor', 'N/A')}")
    report.append(f"- **CPU Cores**: {sys_info.get('cpu_count', 'N/A')}")
    report.append(f"- **CPU Frequency**: {sys_info.get('cpu_freq', 'N/A')} MHz")
    report.append(f"- **Threads Used**: {results.get('num_threads', 1)}")
    report.append(f"- **PyTorch Version**: {sys_info.get('pytorch_version', 'N/A')}\n")
    
    # Accuracy
    report.append("## Accuracy\n")
    acc = results.get('accuracy', {})
    report.append(f"- **Overall Accuracy**: {acc.get('overall_accuracy', 0):.2f}%")
    report.append(f"- **Correct Predictions**: {acc.get('correct', 0)}/{acc.get('total', 0)}\n")
    
    # Latency
    report.append("## Latency\n")
    lat = results.get('latency', {})
    report.append(f"- **Mean**: {lat.get('mean_ms', 0):.2f} ms")
    report.append(f"- **Median**: {lat.get('median_ms', 0):.2f} ms")
    report.append(f"- **Std Dev**: {lat.get('std_ms', 0):.2f} ms")
    report.append(f"- **95th Percentile**: {lat.get('p95_ms', 0):.2f} ms")
    report.append(f"- **99th Percentile**: {lat.get('p99_ms', 0):.2f} ms\n")
    
    # Throughput
    report.append("## Throughput\n")
    thr = results.get('throughput', {})
    report.append(f"- **FPS**: {thr.get('fps', 0):.2f}")
    report.append(f"- **Images/Second**: {thr.get('throughput_images_per_sec', 0):.2f}\n")
    
    # Model Size
    report.append("## Model Size\n")
    size = results.get('model_size', {})
    report.append(f"- **Total Parameters**: {size.get('total_parameters', 'N/A')}")
    report.append(f"- **Model Size**: {size.get('total_size_mb', 0):.2f} MB")
    report.append(f"- **File Size**: {size.get('file_size_mb', 0):.2f} MB\n")
    
    # Save report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"Report saved to {output_path}")
    
    return '\n'.join(report)