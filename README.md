# DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation

> Anonymous code release accompanying the paper submission.

## Demo

Pipeline visualisation on the LERF-OVS *figurines* scene (left to right): the input RGB stream, per-frame SAM masks, and the streaming class-agnostic instance ontology rendered by DIGS.

<table width="100%">
  <tr>
    <th width="33%" align="center">Input RGB</th>
    <th width="33%" align="center">SAM masks (per-frame)</th>
    <th width="33%" align="center">Semantic ontology (ours)</th>
  </tr>
  <tr>
    <td><img src="docs/assets/rgb.gif" width="100%"/></td>
    <td><img src="docs/assets/sam.gif" width="100%"/></td>
    <td><img src="docs/assets/sem.gif" width="100%"/></td>
  </tr>
</table>

## Abstract

Open-vocabulary 3D segmentation on 3D Gaussian scenes is currently approached by binding semantic features to per-Gaussian state, either through gradient training (tens of thousands of steps, 1–4 hours per scene) or via recent closed-form distillation that accelerates the lifting stage; both routes nevertheless commit each primitive to a single feature, so boundary Gaussians spanning multiple 2D instances are forced into a hard decision that degrades retrieval accuracy and visibly blurs the rendered segmentation boundaries. We present **DIGS**, a training-free framework with two stages, class-agnostic mapping and multi-modal encoding, that decouples instance discovery from linguistic naming. At the *Gaussian level*, each primitive maintains an explicit top-*M* label distribution updated by a tempered Dirichlet rule with a provably bounded per-frame injection; preserving multi-peaked posteriors at boundary primitives lets a late-argmax renderer recover clean instance boundaries. A bidirectional state machine aggregates these distributions into a persistent, class-agnostic instance ontology from streaming frames. A subsequent *multi-modal encoding stage* fuses each instance's CLIP visual embedding of its isolated 3D footprint with the CLIP-text embedding of an LLM-generated attribute description, disambiguating visually similar instances. The same ontology supports plug-and-play retrieval (CLIP-text or GroundingDINO-based detection-bridging) without re-running the pipeline. DIGS maps a scene in **1–3 min** on a single A100 and serves 3D-native retrieval in **5.4 ms**; on LERF-OVS it reaches **71.95%** mean mIoU, **+6.85%** over the closest training-free comparator SFS and **+11.40%** over LaGa.

## Installation

```bash
git clone <this-repo>
cd DIGS
pip install -r requirements.txt        # core dependencies
pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

GroundingDINO and the SAM checkpoints should be downloaded separately following the upstream instructions.

## Usage

A minimal LERF-OVS evaluation invocation:

```bash
python eval_lerf_ovs.py \
    -s data/lerf_ovs/<scene> \
    -m data/lerf_ovs/<scene>/gsmap \
    --sam_cache_dir data/lerf_ovs/<scene>/sam_masks \
    --match_mode fusion --fusion_alpha 0.7 \
    --output_dir output/<scene>
```

Per-scene hyperparameters (SAM iou threshold, mapping iterations, embedding crop mode) match those reported in the paper.

## License

This repository contains code derived from the following projects; please respect the upstream licenses:

| Component | Upstream | License |
|---|---|---|
| `gaussian_renderer/`, `scene/`, `utils/`, `arguments/`, `submodules/diff-gaussian-rasterization/`, `submodules/simple-knn/` | [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria) | BSD-style, research/non-commercial |
| `submodules/segment-anything-langsplat/` | [Segment Anything](https://github.com/facebookresearch/segment-anything) (Meta) | Apache 2.0 |
| `submodules/diff-gaussian-rasterization/third_party/glm/` | [GLM](https://github.com/g-truc/glm) | Modified MIT |

Code authored by us is released under the same terms as the upstream 3DGS license — **for research and evaluation use only**.
