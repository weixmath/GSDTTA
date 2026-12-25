# 3D Test-Time Adaptation via Graph Spectral Driven Point Shift (ICCV 2025)

Official PyTorch implementation of **GSDTTA** (*3D Test-Time Adaptation via Graph Spectral Driven Point Shift*, ICCV 2025).

[![arXiv](https://img.shields.io/badge/arXiv-2507.18225-b31b1b.svg)](https://arxiv.org/abs/2507.18225)

**Authors:** Xin Wei, Qin Yang, Yijie Fang, Mingrui Zhu, Nannan Wang (Xidian University)

## Overview

GSDTTA performs online 3D test-time adaptation on corrupted point clouds without accessing source training data by combining:
1. **Graph Spectral Driven Point Shift**: Constructs a $k$-NN point graph, filters high-frequency outliers via radius denoising, transforms coordinates into the graph spectral domain via Graph Fourier Transform (GFT), and optimizes low-frequency spectral shifts with Chamfer distance and entropy/diversity regularization.
2. **Graph Spectral Guided Model Adaptation**: Generates dual-domain pseudo-labels from both geometric features and pooled spectral embeddings, alternating spectral point shift with lightweight model adaptation.

## Installation

### 1. Environment Setup

```bash
conda create -n gsdtta python=3.8 -y
conda activate gsdtta

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision

# Install Python dependencies
pip install -r requirements.txt
```

Please install [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) matching your PyTorch and CUDA version.

### 2. Compile Custom CUDA Extensions (Optional)

GSDTTA uses `extensions/chamfer_dist` for Chamfer Distance regularization. If `nvcc` is unavailable or the CUDA extension is not compiled, `extensions/chamfer_dist/__init__.py` automatically falls back to a pure-PyTorch `torch.cdist` implementation with identical output.

For faster execution or `PointNet++` / `PCT` backbones, you can optionally compile the CUDA extensions:

```bash
# Chamfer Distance (optional; pure-PyTorch fallback is enabled automatically)
cd extensions/chamfer_dist && python setup.py install && cd ../..

# PointNet++ CUDA ops (optional, depending on backbone)
cd pointnet2_pyt && pip install -e . && cd ..
cd PCT_Pytorch/pointnet2_ops_lib && python setup.py install && cd ../..
```

## Data & Pretrained Source Models

Place the corrupted benchmarks under `./data/` (or customize paths in `configs.py`):

- **ModelNet40-C**: Download from the official [ModelNet40-C repository](https://github.com/jiachens/ModelNet40-C) (`data_<corruption>_<severity>.npy` and `label.npy`).
- **ScanObjectNN-C**: Download from [MATE](https://github.com/mirza-m-j/MATE) or [CloudFixer](https://github.com/hwany-j/CloudFixer) (same `.npy` + `label.npy` format).

```text
GSDTTA/
├── data/
│   ├── modelnet40_c/          # ModelNet40-C (.npy files + label.npy)
│   ├── scanobjectnn_c/        # ScanObjectNN-C (.npy files + label.npy)
│   └── modelnet40_ply_hdf5_2048/
└── cor_exp/
    ├── modelnet/<backbone>/model_best_test.pth
    └── scanobjectnn/<backbone>/model_best_test.pth
```

Pretrained source checkpoints for all three paper backbones (`DGCNN`, `CurveNet`, and `PointNeXt`) on `ModelNet40` and `ScanObjectNN` can be downloaded directly from [GitHub Releases (`v1.0.0`)](https://github.com/weixmath/GSDTTA/releases/tag/v1.0.0):

```bash
wget https://github.com/weixmath/GSDTTA/releases/download/v1.0.0/gsdtta_source_checkpoints.tar.gz
tar -xzf gsdtta_source_checkpoints.tar.gz
```

## Evaluation (Test-Time Adaptation)

### Run All 15 Corruptions

```bash
# ModelNet40-C (e.g., DGCNN, severity 5, GPU 0)
bash scripts/eval_gsdtta.sh modelnet dgcnn 5 0

# ScanObjectNN-C (e.g., CurveNet, severity 5, GPU 0)
bash scripts/eval_gsdtta.sh scanobjectnn curvenet 5 0
```

Supported backbones in `configs/{modelnetc,scanobjectnnc}/gft/`: `dgcnn`, `curvenet`, `pointnext`, `pct`, `pointnet`, `pointnet2`, `rscnn`, `simpleview`.

### Run a Single Corruption

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --entry test \
    --model-path cor_exp/modelnet/dgcnn/model_best_test.pth \
    --exp-config configs/modelnetc/gft/dgcnn.yaml \
    --severity 5 \
    --corruption uniform \
    --unmask 100 \
    --iter 10 \
    --output ./baseline/modelnetc/dgcnn/dgcnn_gsdtta.txt
```

## Repository Structure

- `main.py`: Main training and test-time adaptation entry point.
- `third_party/gft_helper.py`: Core GSDTTA implementation (`radius_denoising`, `eig_vector`, `gft`, `igft`, `get_pseudo_labels`, `gft_tta`).
- `third_party/`: Baseline TTA helpers (`bn_helper.py`, `tent_helper.py`, `shot_helper.py`, `pl_helper.py`, `dua_helper.py`).
- `configs/`: YAML experiment configurations for ModelNet40-C, ScanObjectNN-C, and ShapeNet-C.
- `models/`, `dgcnn/`, `CurveNet/`, `PCT_Pytorch/`, `pointnet_pyt/`, `pointnet2_pyt/`, `rs_cnn/`: 3D backbone implementations.
- `extensions/chamfer_dist/`: Chamfer Distance CUDA extension.
- `scripts/eval_gsdtta.sh`: Batch evaluation script across all 15 corruptions.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{wei2025gsdtta,
  title={3D Test-Time Adaptation via Graph Spectral Driven Point Shift},
  author={Wei, Xin and Yang, Qin and Fang, Yijie and Zhu, Mingrui and Wang, Nannan},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2025}
}
```

## Acknowledgements

This codebase is built upon [ModelNet40-C](https://github.com/jiachens/ModelNet40-C) and [SimpleView](https://github.com/princeton-vl/SimpleView). We thank the authors for their open-source contributions.
