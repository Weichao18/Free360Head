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
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Two input portraits and generated front, profile and rear views at two camera pitches. The insets show the corresponding depth maps.">
</p>

**Free360Head** turns a single portrait into a continuous 360° head video. The portrait defines the subject’s appearance, while a separate depth sequence controls the camera path. The camera can even follow a path that never crosses the original viewpoint.

## Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="A frozen VAE encodes the portrait and depth sequence. The video transformer denoises the combined sequence, and the decoder reconstructs only the video frames.">
</p>

A frozen VAE encodes the portrait and the depth maps rendered from a shared 3D head. We prepend the portrait latent to the depth latents, giving Open-Sora’s video transformer a fixed identity reference throughout denoising. We then remove the reference prefix and decode the 49 output frames.

## Results

We evaluate ten portraits per subject, one at a time, across nine camera paths with pitch angles from −40° to +40°. See [Table 3](https://arxiv.org/pdf/2612.19307#page=7) for comparisons with other methods.

| Test subset | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
| :--- | ---: | ---: | ---: | ---: |
| PanoHead synthetic (25 subjects) | 20.1099 | 0.524669 | 0.284672 | 21.6434 |
| RenderMe-360-derived (5 subjects) | 14.4673 | 0.582186 | 0.328257 | 77.8106 |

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
