<h1 align="center">
  Free360Head<br>
  <sub>Continuous-View Full-Head Generation via 3D-Aware Guidance</sub>
</h1>

<p align="center">
  Weichao&nbsp;Liu<sup>1</sup> &nbsp; Weijie&nbsp;Wang<sup>2,6</sup> &nbsp; Jichao&nbsp;Zhang<sup>3</sup> &nbsp; Jingbo&nbsp;Zhang<sup>4</sup> &nbsp; Zhenyu&nbsp;Wu<sup>3</sup><br>
  Zheng&nbsp;Gu<sup>5</sup> &nbsp; Kun&nbsp;Wang<sup>1</sup> &nbsp; Bruno&nbsp;Lepri<sup>2</sup> &nbsp; Weizhi&nbsp;Nie<sup>1</sup>
</p>

<p align="center">
  <sub>¹&nbsp;Tianjin&nbsp;University &nbsp; ²&nbsp;Fondazione&nbsp;Bruno&nbsp;Kessler &nbsp; ³&nbsp;Ocean&nbsp;University&nbsp;of&nbsp;China</sub><br>
  <sub>⁴&nbsp;City&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong &nbsp; ⁵&nbsp;Shenzhen&nbsp;University &nbsp; ⁶&nbsp;University&nbsp;of&nbsp;Trento</sub>
</p>

<p align="center">
  <strong>Submitted to CVPR 2027</strong> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2612.19307">arXiv</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/pdf/2612.19307">PDF</a> &nbsp; · &nbsp;
  <a href="#abstract">Abstract</a> &nbsp; · &nbsp;
  <a href="#method">Method</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Two input portraits and generated front, profile and rear views at two camera pitches. The insets show the corresponding depth maps."><br>
  <em>Each example uses one portrait and two camera paths. Insets show the depth maps that guide each view.</em>
</p>

## Abstract

Generating a continuous free-viewpoint video of a complete human head from a single portrait requires plausible completion of unseen regions, identity preservation, precise trajectory control, and cross-view consistency. Existing 3D-based approaches provide consistent rendering but are limited by the quality of single-image reconstruction, whereas generative approaches produce realistic details but may drift in geometry and identity under large viewpoint changes.

We present **Free360Head**, to the best of our knowledge the first reference-independent 3D-aware trajectory control framework, combining the strengths of both routes. Our method explicitly disentangles identity from trajectory: an arbitrary-view reference portrait specifies identity without defining any output viewpoint, while an identity-agnostic depth sequence independently controls the target trajectory.

Compared with camera-pose conditioning, the depth sequence provides dense, frame-aligned cues for projected silhouette, visible surface, and depth ordering, enabling fine-grained geometric control. Built on the pretrained Open-Sora video diffusion Transformer, Free360Head uses a reference-prefixed latent injection scheme to propagate identity throughout depth-guided video generation. Experiments demonstrate improved target-view fidelity, identity preservation, and trajectory control over existing approaches.

## Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="A frozen VAE encodes the portrait and depth sequence. The video transformer denoises the combined sequence, and the decoder reconstructs only the video frames.">
</p>

- **[Reusable depth guidance](https://arxiv.org/pdf/2612.19307#page=4).** We render depth maps of a shared 3D head along the desired camera path. We can reuse the same sequence across different portraits.
- **[Reference prefix](opensora/models/stdit/vace_full_condition.py).** A frozen VAE encodes the portrait and depth video separately. The portrait latent precedes the depth latents and guides identity throughout denoising.
- **[Joint training](opensora/schedulers/rf/rectified_flow_vace_full.py).** The model learns to reconstruct the portrait and generate the target views together. During [inference](inference.py), we remove the reference prefix before decoding the 49 video frames.

## Quick start

Use Python 3.10 and CUDA 12.1. Weights and data are not included.

```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Inference

Use a portrait, a **49-frame depth video** and a trained Free360Head checkpoint. Set the VAE path in [configs/inference.py](configs/inference.py).

```bash
python inference.py configs/inference.py \
  --checkpoint-path path/to/checkpoint \
  --reference-path inputs/portrait.png \
  --depth-path inputs/depth.mp4
```

The default output is `outputs/samples/free360head.mp4` at 512 × 512 and 24 fps.

### Training

Set the training CSV and Open-Sora checkpoint paths in [configs/train.py](configs/train.py).

```bash
torchrun --standalone --nproc_per_node=4 train.py configs/train.py
```

## Citation

```bibtex
@misc{liu2026free360head,
  title         = {{Free360Head}: Continuous-View Full-Head Generation via {3D}-Aware Guidance},
  author        = {Liu, Weichao and Wang, Weijie and Zhang, Jichao and Zhang, Jingbo and
                   Wu, Zhenyu and Gu, Zheng and Wang, Kun and Lepri, Bruno and Nie, Weizhi},
  year          = {2026},
  eprint        = {2612.19307},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.19307}
}
```

Built on [Open-Sora](https://github.com/hpcaitech/Open-Sora). See [LICENSE](LICENSE) for attribution and license terms.
