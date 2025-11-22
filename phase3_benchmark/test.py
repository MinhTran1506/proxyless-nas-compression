from pathlib import Path
import sys
import os


model_variants = {
        'Original_NAS_FP32': {
            'path': 'checkpoints/nas/Model_NAS_best.pth',
            'description': 'Baseline NAS model (FP32)'
        },
        'Pruned_FP32': {
            'path': 'checkpoints/pruned/model_pruned.pth',
            'description': 'After structured pruning (FP32)'
        },
        'Distilled_FP32': {
            'path': 'checkpoints/distilled/model_distilled.pth',
            'description': 'After knowledge distillation (FP32)'
        },
        'Final_INT8': {
            'path': 'checkpoints/quantized/Model_NAS_Final_INT8.pth',
            'description': 'Final compressed model (INT8)'
        }
    }

print(list(model_variants.keys()))

for variant_name, variant_info in model_variants.items():
    print(f"Variant Name: {variant_name}")
    print(f"Variant Info: {variant_info}")