# DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation

> Anonymous code release accompanying the paper submission.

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

Open-vocabulary 3D Gaussian segmentation typically binds semantic features to per-Gaussian state via per-scene gradient training (1–4 h) or the more recent closed-form distillation. Both commit each primitive to a single feature; therefore, boundary Gaussians spanning multiple 2D instances are forced into a hard decision that degrades retrieval accuracy and yields unstable mask boundaries at render time. We present **DIGS**, a training-free framework with two stages, *class-agnostic mapping* and *multi-modal encoding*, that decouples instance discovery from linguistic naming. At the Gaussian level, our distribution-informed representation maintains an explicit top-*M* label distribution per primitive, updated by a tempered Dirichlet rule; preservation of multi-peaked posteriors at boundary primitives allows a late-argmax renderer to recover clean instance boundaries. A bidirectional state machine aggregates these distributions into a persistent class-agnostic instance ontology. The instance-level encoding stage then fuses the CLIP visual embedding of each instance's isolated 3D footprint with the CLIP-text embedding of an LLM-generated attribute description, disambiguating visually similar instances. DIGS maps a scene in **1–3 min** on a single A100 and serves 3D-native retrieval in **5.4 ms**, reaching **71.95%** mIoU on LERF-OVS, surpassing the strongest training-free baseline SFS and the strongest training-based baseline LaGa, and setting new state-of-the-art performance on LERF-Mask (**91.71%**) and 3D-OVS (**96.45%**).
