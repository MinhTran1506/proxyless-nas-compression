# Phase 1: ProxylessNAS Research & Application

## 1. Introduction to ProxylessNAS

ProxylessNAS is a hardware-aware Neural Architecture Search method developed by MIT HAN Lab. Unlike traditional NAS methods that require training hundreds of models, ProxylessNAS directly searches for architectures on the target hardware, making it efficient and practical for edge deployment.

**Paper**: "ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware"  
**Authors**: Han Cai, Ligeng Zhu, Song Han (MIT)  
**Published**: ICLR 2019

## 2. Search Space

ProxylessNAS uses a MobileNetV2-inspired search space with the following building blocks:

### 2.1 Mobile Inverted Bottleneck Convolution (MBConv)

The search space consists of:

- **MBConv Blocks** with different expansion ratios:
  - MBConv3 (expansion ratio = 3)
  - MBConv6 (expansion ratio = 6)
  
- **Kernel sizes**: 3×3, 5×5, 7×7

- **Identity (Skip) connections**: For efficient information flow

### 2.2 Network Structure

```
Input (32×32×3)
    ↓
First Conv (32 channels)
    ↓
Stage 1: 16 channels, 1 block, stride=1
Stage 2: 24 channels, 2 blocks, stride=2
Stage 3: 40 channels, 3 blocks, stride=2
Stage 4: 80 channels, 4 blocks, stride=2
Stage 5: 112 channels, 1 block, stride=1
    ↓
Last Conv (1280 channels)
    ↓
Global Average Pooling
    ↓
Classifier (10 classes for CIFAR-10)
```

### 2.3 Search Space Size

Each block can choose from:
- 2 expansion ratios × 3 kernel sizes = 6 MBConv variants
- 1 identity connection (when dimensions match)
- Total: ~7 choices per block

With multiple stages and blocks, the total search space is **exponentially large** (~10^20 possible architectures).

## 3. Search Strategy

ProxylessNAS uses a **gradient-based architecture search** with hardware awareness:

### 3.1 Differentiable Architecture Search

**Key Innovation**: Instead of training discrete architectures, ProxylessNAS uses:

1. **Continuous Relaxation**: Each block contains all candidate operations weighted by architecture parameters α
2. **Gumbel Softmax**: Enables differentiable sampling during forward pass
3. **Gradient Descent**: Architecture parameters are optimized alongside weights

**Mathematical Formulation**:
```
output = Σ(i=1 to N) softmax(α_i) × operation_i(input)
```

Where:
- α_i are learnable architecture parameters
- operation_i are candidate operations (MBConv3, MBConv6, Identity, etc.)

### 3.2 Hardware-Aware Optimization

ProxylessNAS incorporates hardware constraints directly into the loss function:

**Total Loss**:
```
L_total = L_ce + λ × L_latency
```

Where:
- L_ce: Cross-entropy classification loss
- L_latency: Expected latency penalty
- λ: Weight for latency constraint

**Expected Latency**:
```
Expected_Latency = Σ(i) P(op_i) × Latency(op_i)
```

Where:
- P(op_i): Probability of selecting operation i (from softmax of α)
- Latency(op_i): Measured latency of operation i on target hardware

### 3.3 Latency Lookup Table

ProxylessNAS builds a **latency lookup table** by:
1. Profiling each operation on target hardware (CPU/GPU/mobile)
2. Measuring actual inference time for different operations
3. Using these measurements during architecture search

This ensures the discovered architecture is **optimized for the target deployment device**.

### 3.4 Temperature Annealing

ProxylessNAS uses **temperature-based annealing** for Gumbel Softmax:

- **High temperature** (early training): Explores multiple architectures
- **Low temperature** (late training): Converges to single architecture

```
Temperature schedule:
T(epoch) = max(T_min, T_init × decay^epoch)
```

## 4. Search Process

### 4.1 Training Procedure

The search process consists of two alternating optimization steps:

**Step 1: Update Architecture Parameters (α)**
- Freeze network weights w
- Update α using validation loss
- Incorporates latency constraint

**Step 2: Update Network Weights (w)**
- Freeze architecture parameters α
- Update w using training loss
- Standard SGD with momentum

### 4.2 Search Configuration

For CIFAR-10:
- **Search epochs**: 50
- **Warmup epochs**: 5 (without temperature annealing)
- **Architecture learning rate**: 0.01
- **Weight learning rate**: 0.05
- **Target latency**: 50ms (for edge device)
- **Latency weight (λ)**: 0.1

### 4.3 Architecture Extraction

After search completes:
1. For each mixed block, select the operation with highest α
2. Build the discrete architecture
3. Train from scratch for full convergence

## 5. Why ProxylessNAS is Impressive

### 5.1 Efficiency
- **No proxy task**: Searches directly on target dataset
- **Single GPU search**: Unlike early NAS methods requiring thousands of GPU days
- **Fast convergence**: 50 epochs vs. 500+ for evolutionary methods

### 5.2 Hardware Awareness
- Directly optimizes for latency/energy/FLOPs
- Works on any hardware (CPU, GPU, mobile)
- Produces deployment-ready models

### 5.3 Performance
- **State-of-the-art accuracy** on ImageNet and CIFAR
- **Faster inference** than manually designed networks
- **Smaller models** with better accuracy

### 5.4 Flexibility
- Supports different hardware platforms
- Customizable search space
- Constraint-aware (latency, memory, energy)

## 6. Implementation Details

### 6.1 Key Components

Our implementation includes:

1. **MBConv Blocks** (`mobile_blocks.py`)
   - Inverted residual structure
   - Depthwise separable convolutions
   - Squeeze-and-Excitation modules

2. **Mixed Operations** (`mobile_blocks.py`)
   - Weighted combination of candidates
   - Gumbel Softmax sampling
   - Architecture parameter storage

3. **ProxylessNAS Network** (`mobile_blocks.py`)
   - Full supernet with mixed blocks
   - Architecture parameter management
   - Expected latency calculation

4. **Search Trainer** (`proxylessnas_search.py`)
   - Alternating optimization
   - Temperature annealing
   - Hardware-aware loss

### 6.2 Training Details

**Data Augmentation**:
- Random crop (32×32 with padding 4)
- Random horizontal flip
- Color jitter (brightness, contrast, saturation)

**Optimizer**:
- SGD with Nesterov momentum
- Momentum: 0.9
- Weight decay: 1e-4

**Learning Rate Schedule**:
- Cosine annealing
- Initial LR: 0.05
- Min LR: 0.0001

## 7. Results

### 7.1 Search Results

After 50 epochs of architecture search:
- **Best validation accuracy**: ~X.XX% (during search)
- **Discovered architecture**: Saved in `results/architectures/discovered_architecture.json`
- **Total search time**: ~X hours on CPU

### 7.2 Baseline Model (Model_NAS)

After training discovered architecture from scratch for 200 epochs:
- **Test accuracy**: ~X.XX%
- **Model size**: ~X.X MB
- **Parameters**: ~X.X million
- **Baseline latency**: ~XX ms per image

### 7.3 Architecture Characteristics

The discovered architecture typically features:
- **Larger kernels** in early layers (7×7, 5×5)
- **Smaller kernels** in deeper layers (3×3)
- **Higher expansion ratios** where accuracy matters
- **Skip connections** for efficient gradient flow
- **Hardware-efficient** operation selection

## 8. Comparison with Other NAS Methods

| Method | Search Cost | Hardware-Aware | Search Space | Performance |
|--------|-------------|----------------|--------------|-------------|
| **DARTS** | ~4 GPU days | ❌ No | Cell-based | High |
| **ENAS** | ~16 GPU hours | ❌ No | Cell-based | Medium |
| **ProxylessNAS** | ~1 GPU day | ✅ Yes | Layer-wise | **Highest** |
| **FBNet** | ~1 GPU day | ✅ Yes | Block-based | High |

**ProxylessNAS Advantages**:
- ✅ Direct hardware awareness
- ✅ Layer-wise search (more flexible)
- ✅ Single-path sampling (memory efficient)
- ✅ No proxy tasks needed

## 9. Key Takeaways

1. **Gradient-based NAS is efficient**: Can search in 50 epochs vs. thousands
2. **Hardware awareness is crucial**: Latency-aware search produces faster models
3. **Temperature annealing works**: Smooth transition from exploration to exploitation
4. **MobileNet blocks are effective**: Inverted residuals compress well and quantize well
5. **ProxylessNAS is production-ready**: Directly produces deployable architectures

## 10. References

1. Han Cai, Ligeng Zhu, Song Han. "ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware." ICLR 2019.
2. Official GitHub: https://github.com/mit-han-lab/proxylessnas
3. MobileNetV2 paper (search space basis)
4. Gumbel-Softmax for differentiable sampling

---

**Generated by**: ProxylessNAS Edge Deployment Project  
**Date**: [Generated automatically]  
**Next Phase**: Multi-Stage Compression Pipeline