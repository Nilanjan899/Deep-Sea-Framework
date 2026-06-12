# Deep C Framework
### High-Performance Convolutional Neural Network Engine

An optimized, minimalist Deep Learning framework engineered completely from scratch in **pure C**. This repository leverages hardware-native compiler vectorization and low-level BLAS (Basic Linear Algebra Subprograms) routines to achieve exceptional execution efficiency on CPU architectures, bypassing the typical runtime overheads associated with high-level interpreted runtimes.

---

## Quick Start

To compile the entire framework stack using maximum hardware optimizations and launch the model training loop, execute the following command within a Windows PowerShell terminal session:

```powershell
.\build.bat
```

---

## Core Optimization & OpenBLAS Integration

This engine routes intensive multi-dimensional tensor computations through **OpenBLAS `sgemm`** (Single-precision General Matrix Multiply).

Rather than processing spatial feature operations via slow, deeply nested multi-loop iterations, this engine utilizes an **Image-to-Column (`im2col`) transformation pipeline**. Every spatial receptive field patch within an input tensor is unrolled into a flat contiguous matrix representation in memory. This allows the framework to compute entire convolutional layer projections simultaneously through highly optimized, cache-aligned row-major matrix multiplications.

### Key Performance Benefits

| Feature | Description |
|---|---|
| **Hardware-Native Vectorization** | Compiled using `-O3 -march=native` flags to maximize advanced instruction set utilization (AVX2 / AVX-512) |
| **Multi-Threaded Acceleration** | Binds operations directly across separate logical CPU threads via `OPENBLAS_NUM_THREADS` configurations |
| **Cache Alignment** | Eliminates localized memory stride misses by preserving flat, sequential arrays for all underlying generalized tensors |

---

## Directory Structure

```
MyDLFramework/
├── OpenBLAS-0.3.33-x64-64/   # Localized OpenBLAS C-API binaries & headers
├── pizza_not_pizza/          # Binary image target training dataset
├── include/                  # Framework Interface Layer Declarations
│   ├── glob.h                # POSIX directory tracking routines
│   ├── layers.h              # Polymorphic neural network layer definitions
│   ├── model.h               # Sequential graph execution structures
│   ├── ops.h                 # Low-level math & OpenBLAS wrappers
│   ├── optim.h               # Weight tuning optimization states (Adam)
│   └── tensor.h              # Generalized multidimensional tensor containers
├── src/                      # Operational Backend Source Implementation
│   ├── glob.c
│   ├── layers.c              # Spatial convolution, LayerNorm, and ReLU blocks
│   ├── model.c
│   ├── ops.c
│   ├── optim.c
│   └── tensor.c
├── stb_image.h               # Single-header image parsing utility
├── main.c                    # Operational training entry point & telemetry
└── build.bat                 # Automated compiler linking automation script
```

---

## Architecture & Core Components

### 1. The Generalized Tensor Container (`Tensor`)

The structural backbone of the network is a 4-dimensional tracking block capable of treating memory polymorphically.

- **Flat Memory Block (`data`):** Contiguous 1D `float` array passed straight to OpenBLAS routines.
- **Matrix Access Layer (`matrix`):** A dual-pointer array map that overlays standard C 2D indexing notation (`tensor->matrix[i][j]`) atop flat memory targets when working with 2D linear states.
- **State Trackers:** Contains embedded tracking slots for gradient backpropagation history arrays alongside independent primary momentum (`m`) and velocity (`v`) parameter states to support element-wise optimization updates.

### 2. Polymorphic Layer Architecture (`Layer`)

C natively lacks explicit class systems. This engine achieves structural polymorphism using **manual function pointer bindings**:

```c
typedef struct Layer Layer;
struct Layer {
    LayerType type;
    void* context;
    Tensor* (*forward)(Layer* self, Tensor* input);
    Tensor* (*backward)(Layer* self, Tensor* grad_output);
    void (*free_layer)(Layer* self);
};
```

Every custom layer block (e.g., `DenseLayer`, `Conv2D`, `LayerNorm`, `ReLU`, `Flatten`, `Sigmoid`) initializes as a standard `Layer` instance while pointing its isolated `context` block to its proprietary weight states and dynamic operational configurations.

### 3. Memory Optimization & Tracking Mechanics

Deep forward iteration paths over multi-layered graphs routinely risk severe heap leakage since every intermediate transformation creates new memory blocks. This framework implements a **static reference tracking register (`ForwardCache`)** that traps every intermediate allocation pointer. At the conclusion of each batch backpropagation sequence, an execution loop sweeps across this register to instantly clear stranded allocations while keeping the primary parameters intact.

---

## Production Training & Telemetry

Below is the verified performance profiling summary recorded during a **10-epoch training run** over the binary classification image dataset.

```
==========================================
   Initializing Deep C Framework CNN
==========================================

Dataset Scan Complete: 1966 Images Parsed
Allocation Setup: 1572 Train Samples | 394 Val Samples

Assembling Bottleneck CNN Architecture Layers...
Engaging Engine Training Sequence Loops with Telemetry (10 Epochs)...
```

### Epoch-by-Epoch Results

| Epoch | Train Loss (RMSE) | Train Acc | Val Acc | Epoch Time |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.4961 | 56.19% | 62.36% | 27.36 s |
| 2 | 0.4808 | 60.81% | 65.00% | 29.36 s |
| 3 | 0.4686 | 64.25% | 67.50% | 30.13 s |
| 4 | 0.4589 | 65.56% | 71.78% | 30.31 s |
| 5 | 0.4427 | 71.50% | 68.22% | 30.56 s |
| 6 | 0.4259 | 74.06% | 65.53% | 29.97 s |
| 7 | 0.4079 | 75.63% | 71.68% | 30.61 s |
| 8 | 0.4034 | 76.63% | 70.48% | 30.06 s |
| 9 | 0.3768 | 80.50% | 70.00% | 30.98 s |
| 10 | 0.3629 | 81.44% | 68.75% | 31.32 s |

### Task Telemetry Breakdown (representative epoch)

| Task | Time | % of Epoch |
|---|---:|:---:|
| Data Load (I/O) | ~2.8 s | ~9.3% |
| Forward Pass | ~8.9 s | ~29.4% |
| Loss / Metric Math | ~0.001 s | ~0.0% |
| Backward Pass | ~15.0 s | ~49.6% |
| Optimizer (Adam) | ~0.052 s | ~0.2% |
| Memory Cleanup | ~0.37 s | ~1.2% |
| Validation Run | ~3.0 s | ~10.0% |

---

*Framework Task Optimization Complete.*