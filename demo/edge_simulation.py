"""
edge_simulation_mod.py

Loads models (PyTorch checkpoint, TorchScript, ONNX FP32, ONNX INT8) and benchmarks them
on CPU (simulated edge device). Measures:
  - model file size (MB)
  - accuracy on CIFAR-10 test set
  - latency (avg, std) over N runs
  - throughput (images/sec)

Requirements:
  pip install onnxruntime onnx numpy torch torchvision psutil

Usage example:
  python edge_simulation_mod.py --models checkpoints/nas/Model_NAS_best.pth checkpoints/onnx/Model_NAS_FP32.onnx checkpoints/onnx/Model_NAS_INT8.onnx
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from pathlib import Path
import onnxruntime as ort
import psutil
import json
import yaml
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# -------------------------
# PARAMETERS (tweak here)
# -------------------------
DEFAULT_BATCH = 1
DEFAULT_NUM_WARMUP = 10
DEFAULT_NUM_RUNS = 500  # for latency averaging (int)
DEVICE = "cpu"  # we force CPU for edge simulation
NUM_THREADS = 1   # simulate limited cores
# -------------------------

# limit threads for deterministic CPU benchmark
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
torch.set_num_threads(NUM_THREADS)
config_path = 'config/nas_config.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

def get_test_loader(batch_size=128):
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = datasets.CIFAR10(root=config['dataset']['root'], train=False, download=False, transform=transform_test)
    loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
    return loader

def model_file_size_mb(path):
    try:
        return os.path.getsize(path) / (1024.0 * 1024.0)
    except:
        return None

# -------------------------
# PyTorch evaluation
# -------------------------
def evaluate_torch_model(model, loader, device="cpu"):
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = 100.0 * correct / total
    return acc

def benchmark_torch_model_inference(model, input_shape=(1,3,32,32), runs=500, warmup=10, device="cpu"):
    model.eval()
    model.to(device)
    dummy = torch.randn(*input_shape).to(device)
    # warmup
    for _ in range(warmup):
        _ = model(dummy)
    latencies = []
    for _ in range(runs):
        t0 = time.time()
        _ = model(dummy)
        t1 = time.time()
        latencies.append((t1 - t0) * 1000.0)  # ms
    lat = np.array(latencies)
    return lat.mean(), lat.std(), (1000.0 / lat.mean())  # avg_ms, std_ms, fps

# -------------------------
# ONNX evaluation & benchmarking
# -------------------------
def create_onnx_session(onnx_path, providers=None, intra_op_num_threads=1, inter_op_num_threads=1):
    if providers is None:
        providers = ['CPUExecutionProvider']

    # Create the session options
    sess_opts = ort.SessionOptions()


    # enable graph optimization level
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # sess = ort.InferenceSession(onnx_path, sess_opts, providers=providers)
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
    return sess

def eval_onnx_accuracy(session, loader):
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

def benchmark_onnx_session(session, input_shape=(1,3,32,32), runs=500, warmup=10):
    input_name = session.get_inputs()[0].name
    dummy = np.random.randn(*input_shape).astype(np.float32)
    # warmup
    for _ in range(warmup):
        session.run(None, {input_name: dummy})
    latencies = []
    for _ in range(runs):
        t0 = time.time()
        session.run(None, {input_name: dummy})
        t1 = time.time()
        latencies.append((t1 - t0) * 1000.0)
    lat = np.array(latencies)
    return lat.mean(), lat.std(), (1000.0 / lat.mean())

# -------------------------
# Helpers to load PyTorch checkpoint or TorchScript
# -------------------------
def load_pth_model(checkpoint_path, model_builder_fn=None, device="cpu"):
    """
    If model_builder_fn is provided, it should construct the model (uninitialized),
    then the function loads state_dict into it. Otherwise attempt to torch.load the object.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        if model_builder_fn is None:
            raise ValueError("Checkpoint contains state_dict. Provide model_builder_fn to construct model.")
        model = model_builder_fn()
        model.load_state_dict(ckpt['model_state_dict'])
        return model
    elif isinstance(ckpt, nn.Module):
        return ckpt
    else:
        # maybe it is a raw state dict
        if isinstance(ckpt, dict):
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                if model_builder_fn is None:
                    raise ValueError("Raw state_dict provided. Please supply model_builder_fn.")
                model = model_builder_fn()
                model.load_state_dict(ckpt)
                return model
        raise ValueError("Unsupported checkpoint format. Provide model_builder_fn if needed.")

# -------------------------
# Main loop
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Edge Simulation Benchmark (ONNX + PyTorch)")
    parser.add_argument('--models', nargs='+', required=True,
                        help='List of model paths (pth, pt, onnx). Example: checkpoints/nas/Model_NAS_best.pth checkpoints/onnx/Model_NAS_FP32.onnx checkpoints/onnx/Model_NAS_INT8.onnx')
    parser.add_argument('--model_builder', type=str, default=None,
                        help='Optional model builder spec module:function for loading .pth state_dicts')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for accuracy eval')
    parser.add_argument('--runs', type=int, default=DEFAULT_NUM_RUNS, help='Number of runs for latency measurement')
    parser.add_argument('--warmup', type=int, default=DEFAULT_NUM_WARMUP, help='Warmup iterations')
    args = parser.parse_args()

    # Resolve model_builder if provided
    model_builder_fn = None
    if args.model_builder:
        module_name, fn_name = args.model_builder.split(':')
        module = __import__(module_name, fromlist=[fn_name])
        model_builder_fn = getattr(module, fn_name)

    test_loader = get_test_loader(batch_size=args.batch_size)

    results = {}
    for model_path in args.models:
        model_path = str(model_path)
        info = {}
        info['file'] = model_path
        info['size_mb'] = model_file_size_mb(model_path)
        print("="*60)
        print("Benchmarking:", model_path)
        ext = Path(model_path).suffix.lower()
        try:
            if ext in ['.pth', '.pt', '.tar']:
                # PyTorch checkpoint or TorchScript
                print(" -> Loading PyTorch model")
                model = None
                if ext == '.pt':
                    # TorchScript
                    model = torch.jit.load(model_path, map_location=DEVICE)
                    acc = evaluate_torch_model(model, test_loader, device=DEVICE)
                    info['accuracy'] = acc
                    mean_ms, std_ms, fps = benchmark_torch_model_inference(model, input_shape=(1,3,32,32), runs=args.runs, warmup=args.warmup, device=DEVICE)
                    info.update({'latency_ms': mean_ms, 'latency_std_ms': std_ms, 'throughput_fps': fps})
                else:
                    # .pth checkpoint
                    model = load_pth_model(model_path, model_builder_fn=model_builder_fn, device=DEVICE)
                    acc = evaluate_torch_model(model, test_loader, device=DEVICE)
                    info['accuracy'] = acc
                    mean_ms, std_ms, fps = benchmark_torch_model_inference(model, input_shape=(1,3,32,32), runs=args.runs, warmup=args.warmup, device=DEVICE)
                    info.update({'latency_ms': mean_ms, 'latency_std_ms': std_ms, 'throughput_fps': fps})
            elif ext == '.onnx':
                print(" -> Loading ONNX model")
                sess = create_onnx_session(model_path)
                # Accuracy (batch evaluation)
                acc = eval_onnx_accuracy(sess, test_loader)
                info['accuracy'] = acc
                mean_ms, std_ms, fps = benchmark_onnx_session(sess, input_shape=(1,3,32,32), runs=args.runs, warmup=args.warmup)
                info.update({'latency_ms': mean_ms, 'latency_std_ms': std_ms, 'throughput_fps': fps})
            else:
                print("Unsupported file extension:", ext)
                info['error'] = f"Unsupported ext {ext}"
        except Exception as e:
            print("Error benchmarking model", model_path, e)
            info['error'] = str(e)

        results[model_path] = info
        print("Result:", json.dumps(info, indent=2))
        print("="*60)

    # Save results to file
    out_path = "results/edge_benchmark_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("All done. Results saved to", out_path)

if __name__ == "__main__":
    main()
