# Face Reconstruction & Text Generator

This repository contains two primary machine learning sub-projects implemented from scratch in Python:
1. **Face Reconstruction using PCA**
2. **N-Gram Character-Level Language Model for Text Generation**

## 1. Face Reconstruction (PCA)

Utilizes Principal Component Analysis (PCA) to project high-dimensional image data (such as human faces) into a lower-dimensional subspace and reconstruct them. This demonstrates how variance can be preserved while drastically reducing the dimensions of the dataset.

### Core Features
- Compute sample covariance matrices.
- Perform eigendecomposition to extract top `k` principal components.
- Project images into the PCA subspace.
- Reconstruct and visualize images from their lower-dimensional representations.

## 2. N-Gram Language Model

An N-Gram character-level language model capable of learning text patterns and generating new text based on seed strings.

### Core Features
- Custom `n` parameter for context window sizing.
- Computes probabilities for character occurrences given preceding context.
- Generates realistic text sequences programmatically.
- Calculates string log-probabilities and evaluate model perplexity.

## Repository Structure
```
.
├── dataset/         # Datasets (.npy face arrays, sample text)
├── src/
│   └── model.py     # Core implementations for PCA and N-Grams
├── tests/           # Runnable demo / smoke-test scripts
└── requirements.txt
```

> Note: the large `.npy` face datasets are git-ignored. Place `celeba_60x50.npy`
> and `celeba_218x178x3.npy` in `dataset/` before running the PCA scripts.

## Getting Started

### Prerequisites

- Python 3.8+
- NumPy, SciPy, Matplotlib (Matplotlib is only needed for the PCA visualization)

### Installation

```bash
git clone <your-repository-url>
cd "Face Reconstruction & Text Generator"
pip install -r requirements.txt
```

### Running

Run any of the scripts from the repository root:

```bash
# PCA: reconstruct a face and display original vs. reconstruction
python tests/test_pca.py

# N-gram: train on the sample text and generate from a seed
python tests/test_sample_ngram.py

# N-gram: full end-to-end checks on Shakespeare text
python tests/test_ngram.py
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
