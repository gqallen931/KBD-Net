# KBD-Net

Official research repository for **KBD-Net (Kernel Basis Decomposition Network)**, a convolutional architecture for adaptive multi-scale visual representation learning.

> **Status:** The associated manuscript is currently under review. This repository is a research preview. Documentation, pretrained weights, and complete reproducibility materials will be updated after the review process.

## Overview

KBD-Net explores input-adaptive convolution through a compact set of multi-scale kernel bases and a lightweight routing mechanism. The repository currently contains the core model implementation and training pipeline used for internal research.

## Repository layout

```text
configs/      Experiment configurations
kbdnet/       Model, data, training, and utility modules
scripts/      Experiment launch scripts
main.py       Training entry point
inference.py  Evaluation entry point
```

## Installation

```bash
conda env create -f environment.yml
conda activate kbdnet
```

Alternatively:

```bash
pip install -r requirements.txt
```

## Research-use notice

- The manuscript, reported results, and implementation may change during review.
- Pretrained checkpoints and the final evaluation protocol are not yet publicly released.
- Please do not treat the current repository as an archival release.

## Citation

Citation information will be added when the manuscript becomes publicly available.

## License

This repository is released under the [MIT License](LICENSE).
