# DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation

Zhifan Zeng<sup>1</sup>, Wenbo Xiao<sup>1</sup>, Arcot Sowmya<sup>1</sup>, Changming Sun<sup>2</sup>

<sup>1</sup>UNSW Sydney &nbsp;&nbsp; <sup>2</sup>CSIRO Technology

**NeurIPS 2026** &nbsp;|&nbsp; [Paper](https://arxiv.org/abs/2610.16177)

<table width="100%">
  <tr>
    <th width="33%" align="center">Rendered RGB</th>
    <th width="33%" align="center">SAM masks (per-frame)</th>
    <th width="33%" align="center">Instance ontology (ours)</th>
  </tr>
  <tr>
    <td><img src="docs/assets/rgb.gif" width="100%"/></td>
    <td><img src="docs/assets/sam.gif" width="100%"/></td>
    <td><img src="docs/assets/sem.gif" width="100%"/></td>
  </tr>
</table>

This repository contains the official implementation of the paper "DIGS: Distribution-Informed Gaussian Splatting
for Training-Free Open-Vocabulary 3D Segmentation" (NeurIPS 2026), which can be found
[here](https://arxiv.org/abs/2610.16177). This release covers the mapping pipeline and the evaluation on LERF-OVS
and Replica.

## Cloning the Repository

```shell
git clone https://github.com/ZephyrZos/DIGS.git
cd DIGS
```

## Overview

DIGS segments a trained 3D Gaussian Splatting scene by open-vocabulary text queries without any per-scene training.
The codebase has three components:

- **Class-agnostic mapping** (`digs/`). Every Gaussian keeps a top-M distribution over instance IDs. Per-frame SAM
  masks are associated with the rendered instance map by Hungarian matching and accumulated with a tempered
  Dirichlet update. Instance maps are rendered with a late argmax over the blended distributions.
- **Instance encoding and retrieval** (`digs/encoding.py`). Each stable instance is rendered in isolation from its
  largest views and encoded with CLIP. Text queries are answered by cosine retrieval over the instances.
- **Evaluation scripts** for LERF-OVS under the OpenGaussian protocol and for Replica under the Gaga and ObjectGS
  protocols.

Scenes are reconstructed with Mip-Splatting (`train.py`). `submodules/diff-gaussian-rasterization` is its rasterizer
extended to return, for every pixel, the indices and blending weights of the first 50 Gaussians along the ray.

## Datasets

| Benchmark | Source | Preparation |
|---|---|---|
| LERF-OVS | [LangSplat](https://github.com/minghanqin/LangSplat) ("Expanded LERF Dataset and COLMAP Data") | `python tools/prepare_lerf_ovs.py --root data/lerf_ovs` |
| Replica, Gaga protocol | [Gaga](https://github.com/weijielyu/Gaga/blob/main/USAGE.md) (pre-processed Replica) | `python tools/prepare_replica.py --root data/replica` |
| Replica, ObjectGS protocol | [NICE-SLAM](https://github.com/cvg/nice-slam) (`Replica.zip`) and the semantic labels of [Hier-SLAM](https://github.com/LeeBY68/Hier-SLAM) | `python tools/prepare_replica_objectgs.py --root data/replica_slam` |

The scripts expect the following layout:

```
data
|---lerf_ovs
|   |---<figurines | ramen | teatime | waldo_kitchen>
|       |---images
|       |---sparse
|       |---segmentations
|---replica
|   |---<office_0 ... office_4 | room_0 | room_1 | room_2>
|       |---images
|       |---input
|       |---sparse
|       |---semantic_instance
|---replica_slam
    |---cam_params.json
    |---<office0 ... office4 | room0 | room1 | room2>
        |---results
        |---semantic_class
        |---traj.txt
```

- `tools/prepare_lerf_ovs.py` rasterises the polygon annotations in `lerf_ovs/label/` into `segmentations/`.
- `tools/prepare_replica.py` writes `train_split.txt` and `test_split.txt` so that the train and test views of Gaga
  are used.
- `tools/prepare_replica_objectgs.py` links the frames into `images/` and writes a COLMAP model with the
  ground-truth poses and an initial point cloud back-projected from the depth maps. Every 8th frame is a test view.

## Setup

### Requirements

- CUDA-ready GPU
- Conda (recommended for easy setup)
- C++ compiler and CUDA toolkit for the PyTorch extensions
- Python 3.10 and PyTorch 2.1.2 (CUDA 12.1 build)

### Environment

```shell
conda create -n digs python=3.10 -y
conda activate digs
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
```

### Checkpoints

Download the SAM ViT-H checkpoint to `ckpts/`:

```shell
mkdir -p ckpts
wget -P ckpts https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

The CLIP model (OpenCLIP ViT-B/16, `laion2b_s34b_b88k`) is downloaded from Hugging Face on first use.

## Pipeline

### LERF-OVS, OpenGaussian protocol

`bash scripts/lerf_ovs.sh` runs the steps below for the four scenes; pass scene names to run a subset, e.g.
`bash scripts/lerf_ovs.sh figurines`.

- **Step 1: Train the 3D Gaussian scene.**
  ```shell
  python train.py -s data/lerf_ovs/figurines -m output/lerf_ovs/figurines --eval
  ```
- **Step 2: Extract the SAM masks.**
  ```shell
  python extract_sam_masks.py --images data/lerf_ovs/figurines/images --output data/lerf_ovs/figurines/sam_masks
  ```
- **Step 3: Map, encode and evaluate.** The script runs the class-agnostic mapping over the training views, encodes
  the stable instances with CLIP and answers the text queries of the benchmark.
  ```shell
  python eval_lerf_ovs.py -s data/lerf_ovs/figurines -m output/lerf_ovs/figurines \
      --mask_dir data/lerf_ovs/figurines/sam_masks --output_dir results/lerf_ovs
  ```
  It writes `results.json` (mIoU, mAcc and the instances matched to every query), `label_maps.npz` (rendered
  instance maps of the annotated frames) and `instance_embeddings.pth` to `results/lerf_ovs/figurines/`.
- **Step 4: Summarise the scenes.**
  ```shell
  python tools/summarize.py results/lerf_ovs
  ```

### Replica, Gaga protocol

`bash scripts/replica.sh` runs both steps for the eight scenes.

- **Step 1: Train the 3D Gaussian scene.**
  ```shell
  python train.py -s data/replica/office_0 -m output/replica/office_0 --eval
  ```
- **Step 2: Map and evaluate.** SAM masks of the training views are generated on the first run and cached in
  `data/replica/office_0/sam_masks`.
  ```shell
  python eval_replica.py -s data/replica/office_0 -m output/replica/office_0 --output_dir results/replica
  ```

### Replica, ObjectGS protocol

`bash scripts/replica_objectgs.sh` runs the steps for the eight scenes, including the data preparation.

- **Step 1: Train the 3D Gaussian scene.**
  ```shell
  python train.py -s data/replica_slam/office0 -m output/replica_objectgs/office0 --eval
  ```
- **Step 2: Map and evaluate.**
  ```shell
  python eval_replica_objectgs.py -s data/replica_slam/office0 -m output/replica_objectgs/office0 \
      --output_dir results/replica_objectgs
  ```

When several jobs share a machine, limit the CPU threads of each one (e.g. `OMP_NUM_THREADS=8`).

## Citation

```bibtex
@inproceedings{zeng2026digs,
  title     = {{DIGS}: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary {3D} Segmentation},
  author    = {Zeng, Zhifan and Xiao, Wenbo and Sowmya, Arcot and Sun, Changming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[Mip-Splatting](https://github.com/autonomousvision/mip-splatting),
[Segment Anything](https://github.com/facebookresearch/segment-anything),
[OpenCLIP](https://github.com/mlfoundations/open_clip), [LangSplat](https://github.com/minghanqin/LangSplat),
[OpenSplat3D](https://github.com/VisualComputingInstitute/opensplat3d) and [Gaga](https://github.com/weijielyu/Gaga).
We thank the authors for releasing their code and data.

## License

This project is built on 3D Gaussian Splatting and Mip-Splatting and is released under the Gaussian-Splatting
License (see [LICENSE.md](LICENSE.md)), which permits non-commercial research and evaluation use only.
