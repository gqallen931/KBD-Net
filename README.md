# KBD-Net

**English** | [简体中文](#简体中文)

PyTorch implementation of **KBD-Net (Kernel Basis Decomposition Network)**, a convolutional architecture for adaptive multi-scale visual representation learning.

> **Research status:** The associated manuscript is currently under review. The code is provided as a research preview. Model weights, finalized results, and complete reproduction materials will be released after the review process.

## Overview

KBD-Net introduces an input-adaptive convolutional operator built from a compact set of multi-scale kernel bases. A lightweight routing module predicts sample-dependent mixing weights, allowing the network to adjust its spatial response to different visual inputs.

The current repository includes:

- the core KBD convolution and network implementation;
- training and evaluation entry points;
- data-loading and optimization utilities;
- representative configuration files for CIFAR and ImageNet-style datasets.

To avoid presenting non-archival results while the manuscript is under review, detailed benchmarks, ablation tables, pretrained checkpoints, and paper-specific reproduction instructions are intentionally omitted for now.

## Repository structure

```text
KBD-Net/
├── configs/                 Experiment configurations
├── kbdnet/
│   ├── data/                Dataset and augmentation utilities
│   ├── engine/              Training and optimization utilities
│   ├── models/              KBD-Conv, KBD-Net, and baseline models
│   └── utils/               General and visualization utilities
├── scripts/                 Experiment launch scripts
├── main.py                  Training entry point
├── inference.py             Evaluation entry point
├── environment.yml          Conda environment
└── requirements.txt         Python dependencies
```

## Installation

Python 3.10 or later is recommended.

Using Conda:

```bash
conda env create -f environment.yml
conda activate kbdnet
```

Using pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the virtual environment with `.venv\Scripts\activate`.

## Quick start

Run a training configuration:

```bash
python main.py --config configs/cifar100/kbd_net_full.yaml
```

Evaluate a checkpoint:

```bash
python inference.py \
  --checkpoint /path/to/checkpoint.pth \
  --config configs/cifar100/kbd_net_full.yaml \
  --dataset cifar100 \
  --data-root /path/to/data
```

CIFAR datasets can be downloaded through the data pipeline. ImageNet-style datasets must be prepared locally in a standard class-folder layout.

## Using KBD-Conv

```python
import torch
from kbdnet.models.kbd_conv import KBDConv2d

layer = KBDConv2d(
    in_channels=64,
    out_channels=128,
    num_basis=4,
    dilations=[1, 2, 3, 4],
)

x = torch.randn(2, 64, 32, 32)
y = layer(x)
print(y.shape)
```

See the files under `configs/` and the command-line help for the currently supported options:

```bash
python main.py --help
python inference.py --help
```

## Reproducibility and release plan

The repository is being maintained alongside an active submission. Interfaces and configurations may change before the archival release. After the review process, the repository is expected to add:

- finalized experiment settings;
- verified benchmark and ablation results;
- pretrained checkpoints where redistribution is permitted;
- complete citation information.

Please use a commit hash when building on this preview.

## Citation

Citation information will be added when the manuscript becomes publicly available. Until then, please refer to this repository by name and URL.

## License

This project is released under the [MIT License](LICENSE).

---

# 简体中文

[English](#kbd-net) | **简体中文**

**KBD-Net（核基分解网络，Kernel Basis Decomposition Network）** 的 PyTorch 实现。该网络面向自适应多尺度视觉表征学习。

> **研究状态：** 相关论文目前正在审稿。本仓库现阶段作为研究预览开放。模型权重、最终实验结果和完整复现材料将在审稿结束后更新。

## 项目简介

KBD-Net 采用一组紧凑的多尺度核基构建输入自适应卷积算子。轻量级路由模块根据输入预测样本相关的混合权重，使网络能够针对不同视觉输入调整其空间响应。

当前仓库包括：

- KBD 卷积与 KBD-Net 的核心实现；
- 训练和评估入口；
- 数据加载与优化工具；
- 面向 CIFAR 和 ImageNet 类数据集的代表性配置文件。

论文仍在审稿，因此本仓库暂不公开详细性能对比、消融实验表、预训练权重及与论文逐项对应的完整复现说明，以避免将尚未定稿的结果作为正式版本传播。

## 项目结构

```text
KBD-Net/
├── configs/                 实验配置
├── kbdnet/
│   ├── data/                数据集与数据增强工具
│   ├── engine/              训练与优化工具
│   ├── models/              KBD-Conv、KBD-Net 和基线模型
│   └── utils/               通用工具与可视化工具
├── scripts/                 实验启动脚本
├── main.py                  训练入口
├── inference.py             评估入口
├── environment.yml          Conda 环境配置
└── requirements.txt         Python 依赖
```

## 安装

推荐使用 Python 3.10 或更高版本。

使用 Conda：

```bash
conda env create -f environment.yml
conda activate kbdnet
```

使用 pip：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows 用户可使用 `.venv\Scripts\activate` 激活虚拟环境。

## 快速开始

运行训练配置：

```bash
python main.py --config configs/cifar100/kbd_net_full.yaml
```

评估已有权重：

```bash
python inference.py \
  --checkpoint /path/to/checkpoint.pth \
  --config configs/cifar100/kbd_net_full.yaml \
  --dataset cifar100 \
  --data-root /path/to/data
```

CIFAR 数据集可通过数据处理流程自动下载。ImageNet 类数据集需要在本地按照标准类别文件夹结构准备。

## 使用 KBD-Conv

```python
import torch
from kbdnet.models.kbd_conv import KBDConv2d

layer = KBDConv2d(
    in_channels=64,
    out_channels=128,
    num_basis=4,
    dilations=[1, 2, 3, 4],
)

x = torch.randn(2, 64, 32, 32)
y = layer(x)
print(y.shape)
```

有关当前支持的配置和命令行选项，请查看 `configs/` 目录及帮助信息：

```bash
python main.py --help
python inference.py --help
```

## 复现与发布计划

本仓库与在审论文同步维护，在正式归档版本发布前，部分接口和配置仍可能调整。审稿结束后，计划补充：

- 最终实验配置；
- 经核验的性能与消融结果；
- 在许可范围内可公开的预训练权重；
- 完整引用信息。

如需在当前研究预览版本上开展工作，建议记录所使用的具体提交哈希。

## 引用

论文正式公开后将补充引用信息。在此之前，可使用项目名称及仓库链接引用本项目。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
