# Free360Head: Continuous-View Full-Head Generation via 3D-Aware Guidance

**Submitted to CVPR 2027** · [arXiv:2612.19307](https://arxiv.org/abs/2612.19307) · [PDF](https://arxiv.org/pdf/2612.19307)

Free360Head generates a full-head video from a single portrait, using a 49-frame depth video to guide the camera path.

## Installation

Use Python 3.10 and CUDA 12.1. Weights and data are not included.

```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Training

Set the training CSV and Open-Sora checkpoint paths in [configs/train.py](configs/train.py).

```bash
torchrun --standalone --nproc_per_node=4 train.py configs/train.py
```

## Inference

Set the VAE path in [configs/inference.py](configs/inference.py) and use a trained Free360Head checkpoint.

```bash
python inference.py configs/inference.py \
  --checkpoint-path path/to/checkpoint \
  --reference-path inputs/portrait.png \
  --depth-path inputs/depth.mp4
```
