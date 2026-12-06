# DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation

Zhifan Zeng<sup>1</sup>, Wenbo Xiao<sup>1</sup>, Arcot Sowmya<sup>1</sup>, Changming Sun<sup>2</sup>

<sup>1</sup>UNSW Sydney &nbsp;&nbsp; <sup>2</sup>CSIRO Technology

**NeurIPS 2026** &nbsp;|&nbsp; [Paper](https://arxiv.org/abs/2610.16177)

> The full code will be released after the NeurIPS 2026 conference.

## Demo

Pipeline visualisation on the LERF-OVS *figurines* scene (left to right): the 3DGS-rendered RGB along the training trajectory, the cached per-frame SAM masks that drive mapping, and the streaming class-agnostic instance ontology rendered by DIGS.

<table width="100%">
  <tr>
    <th width="33%" align="center">Rendered RGB</th>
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

Open-vocabulary 3D Gaussian segmentation typically binds semantic features to the per-Gaussian state via per-scene gradient training (taking 1–4 h) or the more recent closed-form distillation. Both commit each primitive to a single feature; therefore, boundary Gaussians spanning multiple 2D instances are forced into a hard decision that degrades retrieval accuracy and yields unstable mask boundaries at render time. We present **DIGS**, a training-free framework with two stages, *class-agnostic mapping* and *multi-modal encoding*, that decouples instance discovery from linguistic naming. At the Gaussian level, our distribution-informed representation maintains an explicit top-*M* label distribution per primitive, updated by a tempered Dirichlet rule; preservation of multi-peaked label distributions at boundary primitives allows a late-argmax renderer to recover clean instance boundaries. A bidirectional state machine aggregates these distributions into a persistent class-agnostic instance ontology. The instance-level encoding stage then fuses the CLIP visual embedding of each instance's isolated 3D footprint with the CLIP-text embedding of an LLM-generated attribute description, disambiguating visually similar instances. On a single A100, DIGS completes mapping and instance encoding on LERF-OVS in **1.0–3.2 min** per scene, depending on whether LLM fusion is enabled, and serves native 3D queries in **5.4 ms**. It reaches **71.95%** mean mIoU on LERF-OVS, outperforming both the training-free SFS and training-based LaGa baselines. DIGS also achieves the highest mean mIoU on LERF-Mask and 3D-OVS and surpasses Gaga and ObjectGS on Replica under their respective evaluation protocols.

## Citation

```bibtex
@inproceedings{zeng2026digs,
  title     = {{DIGS}: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary {3D} Segmentation},
  author    = {Zeng, Zhifan and Xiao, Wenbo and Sowmya, Arcot and Sun, Changming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
