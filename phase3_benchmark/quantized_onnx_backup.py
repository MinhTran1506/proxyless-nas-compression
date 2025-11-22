import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_model", type=str, required=True)
    parser.add_argument("--output_onnx", type=str, required=True)
    parser.add_argument("--model_builder", type=str, required=True)
    args = parser.parse_args()

    module_name, fn_name = args.model_builder.split(":")
    module = __import__(module_name, fromlist=[fn_name])
    build_fn = getattr(module, fn_name)

    print(f"Loading FP32 model: {args.fp32_model}")
    ckpt = torch.load(args.fp32_model, map_location="cpu", weights_only=False)

    # ---- FIX: extract model_state_dict ----
    if "model_state_dict" in ckpt:
        print("Detected training checkpoint — using model_state_dict")
        state_dict = ckpt["model_state_dict"]
    else:
        print("Detected pure state_dict")
        state_dict = ckpt

    model_fp32 = build_fn()
    model_fp32.load_state_dict(state_dict, strict=False)
    model_fp32.eval()

    print("\nPreparing FX quantization...")
    qconfig = get_default_qconfig("fbgemm")
    
    # Create example input
    example_inputs = (torch.randn(1, 3, 32, 32),)
    
    # FIXED: Added example_inputs parameter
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

    print(f"Exporting to ONNX: {args.output_onnx}")
    torch.onnx.export(
        quantized,
        example_inputs[0],  # Use the same example input
        args.output_onnx,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print("DONE ✓ INT8 ONNX exported successfully.")

if __name__ == "__main__":
    main()