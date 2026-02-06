# Micrograd C++: MNIST from Scratch

A lightweight, deep learning framework built from scratch in C++. This project implements a custom Autograd engine, Tensor operations, and optimizer(Adagrad , RMSProp & Adam) to train a Multi-Layer Perceptron (MLP) on the MNIST dataset.

The engine achieves **96.1% accuracy** on the MNIST test set without using any external ML libraries (like PyTorch or TensorFlow), relying only on the C++ Standard Library.

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| **`Tensor/micrograd.hpp`** | Core Autograd engine. Implements the `Tensor` class, DAG construction, and backpropagation logic. |
| **`Tensor/MLP.hpp`** | Neural Network modules. Implements `Layer` (Linear + Tanh), crossEntropy and `MLP` classes for defining architectures. |
| **`Tensor/optimizer.hpp`** | Optimization algorithms. Implements the `Adam`,`Adagrad`,`RMSProp` optimizer with momentum and bias correction. |
| **`Scalar/...`** | These files contain the similar scalar implementations. This was developped for intution and then advanced to tensors. Based directly on Andrej Karpathy's micrograd implementation in Python.
| **`MINSTData/minstmain.cpp`** | The training loop. Handles data loading, preprocessing, the training/eval loop, and logging. |
| **`MINSTData/rawImages.hpp`** | Utilities for parsing the raw MNIST binary files (`idx3-ubyte` format). |

## 🚀 Key Features and fixes
* **Dynamic Autograd:** Builds a computational graph on the fly using smart pointers and lambdas.
* **Memory Efficient:** Solved circular reference memory leaks using raw pointer capture in closures.
* **Custom Optimizers:** Implemented Adam with momentum (`m`) and velocity (`v`) tracking.
* **Stable Training:** Features Xavier Initialization, Input Normalization, and Cross-Entropy Loss with Softmax stability fixes.

## 📦 Dataset Setup

The MNIST dataset is not included in this repository to keep the download size small. You must download the data yourself before running the training.

1.  **Download** the 4 files from the official site: [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/)
    * `train-images-idx3-ubyte.gz`
    * `train-labels-idx1-ubyte.gz`
    * `t10k-images-idx3-ubyte.gz`
    * `t10k-labels-idx1-ubyte.gz`

2.  **Unzip/Extract** the files. You should end up with 4 uncompressed binary files (e.g., `train-images-idx3-ubyte`).

3.  **Place them** in the MNISTData directory of this project (same folder as `minstmain.cpp`).

> **Note:** The `rawImages.hpp` parser expects these files to be present in the working directory. If you see a "File not found" error, ensure the unzipped files are in the correct folder.


## 📈 The Optimization Journey

Below is the progression of performance and memory optimization.

| Stage | Architecture | Optimization / Fixes Applied | Memory | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **1. Initial** | 784 → 64 → 10 | Baseline implementation. Issues with unnormalized inputs and massive memory leaks due to `shared_ptr` cycles. | **1.26 GB** 🔴 | **10.3%** (Random) |
| **2. The Fix** | 784 → 64 → 10 | Fixed Memory Leak (weak capture), Normalized Inputs (`/255.0`), Applied Xavier Initialization. | **424 MB** 🟢 | **79.1%** |
| **3. Tuning** | 784 → 64 → 10 | Switched to **Cross Entropy Loss** (from MSE), added Data Shuffling, and implemented Learning Rate Decay. | **428 MB** | **91.1%** |
| **4. Scale Up** | **784 → 512 → 256 → 10** | Expanded network width and depth. Added capacity to learn complex geometric features. | **443 MB** | **96.1%** 🚀 |

### Visualizing the Loss Convergence
* **Stage 1 (MSE/Unstable):** Loss fluctuated wildly (`180.0` → `1.0` → `5.0`).
* **Stage 4 (CrossEntropy/Stable):** Smooth convergence from `0.11` down to `0.001`.

## 🛠️ Build & Run

### Prerequisites
* G++ compiler (supporting C++11 or higher)
* MNIST Dataset files (`train-images`, `train-labels`, etc.) placed in the MINStData directory.

### Compilation
*Head on to the MINSTData folder
```bash
g++ -o mnist_train minstmain.cpp Tensor/micro.cpp Tensor/MLP.cpp -O3