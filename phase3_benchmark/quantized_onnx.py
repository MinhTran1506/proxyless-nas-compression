# quantized_onnx.py (modified to be importable)
import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def quantize_model(fp32_model_path, output_onnx_path, model_builder):
    """
    Quantize FP32 model to INT8 ONNX
    
    Args:
        fp32_model_path: Path to FP32 PyTorch model
        output_onnx_path: Path for output ONNX model  
        model_builder: Model builder function string (module:function)
    """
    print(f"Loading FP32 model: {fp32_model_path}")
    ckpt = torch.load(fp32_model_path, map_location="cpu", weights_only=False)

    # Extract model_state_dict
    if "model_state_dict" in ckpt:
        print("Detected training checkpoint — using model_state_dict")
        state_dict = ckpt["model_state_dict"]
    else:
        print("Detected pure state_dict")
        state_dict = ckpt

    # Import and build model
    # module_name, fn_name = model_builder.split(":")
    # module = __import__(module_name, fromlist=[fn_name])
    # build_fn = getattr(module, fn_name)

    # model_fp32 = build_fn()
    model_fp32 = model_builder
    model_fp32.load_state_dict(state_dict, strict=False)
    model_fp32.eval()

    print("\nPreparing FX quantization...")
    qconfig = get_default_qconfig("fbgemm")
    
    # Create example input
    example_inputs = (torch.randn(1, 3, 32, 32),)
    
    # Prepare for quantization
    prepared = prepare_fx(model_fp32, {"": qconfig}, example_inputs=example_inputs)

    print("Running calibration with dummy data...")
    with torch.no_grad():
        # Calibrate with a few more examples
        for _ in range(10):
            example = torch.randn(1, 3, 32, 32)
            prepared(example)

    print("Converting to INT8...")
    quantized = convert_fx(prepared)
    quantized.eval()

    print(f"Exporting to ONNX: {output_onnx_path}")
    torch.onnx.export(
        quantized,
        example_inputs[0],
        output_onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print("DONE ✓ INT8 ONNX exported successfully.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_model", type=str, required=True)
    parser.add_argument("--output_onnx", type=str, required=True)
    parser.add_argument("--model_builder", type=str, required=True)
    args = parser.parse_args()

    quantize_model(args.fp32_model, args.output_onnx, args.model_builder)

if __name__ == "__main__":
    main()