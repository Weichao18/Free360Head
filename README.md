# Free360Head: Continuous-View Full-Head Generation via 3D-Aware Guidance

**Submitted to CVPR 2027** · [arXiv:2612.19307](https://arxiv.org/abs/2612.19307) · [PDF](https://arxiv.org/pdf/2612.19307)

Free360Head generates a full-head video from a single portrait. A depth sequence controls the camera path independently of the portrait’s viewpoint.

[Installation](#installation) · [Checkpoints](#checkpoints) · [Inference](#inference) · [Training](#training)

## Installation

The reference environment uses Linux, Python 3.10 and PyTorch 2.2.2 with CUDA 12.1. The default configurations require an NVIDIA GPU with BF16 support. Install the CUDA build of PyTorch first, then install the remaining packages from [requirements.txt](requirements.txt).

```bash
git clone https://github.com/Weichao990430/Free360Head.git
cd Free360Head
conda create -n free360head python=3.10 -y
conda activate free360head

python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
```

Run the following commands from the repository root to check imports and list the available options without loading weights.

```bash
python inference.py --help
python train.py --help
```

## Checkpoints

The repository includes the training and inference code. Supply the weights, portraits and videos separately.

| Weights | Used for | Path or argument |
| --- | --- | --- |
| Open-Sora VAE v1.3 | Training and inference | `--vae-path ckpts/OpenSora-VAE-v1.3` |
| Open-Sora STDiT v4 | Initializing the training model | `--ckpt-path ckpts/OpenSora-STDiT-v4` |
| Trained Free360Head model | Inference | `--checkpoint-path` pointing to a saved epoch directory or its `model/` subdirectory |

Keep the Open-Sora configuration and weights together in each pretrained model directory. For Free360Head, keep `model/pytorch_model.bin.index.json` and all the shards listed in that index. If you only have the Open-Sora weights, follow [Training](#training) first.

## Inference

Choose one portrait and a precomputed depth video with **exactly 49 frames**. The portrait supplies the identity. To change the camera path for the same person, keep the portrait fixed and replace the depth video.

Replace the example checkpoint path with the directory from your training run.

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py configs/inference.py \
  --vae-path ckpts/OpenSora-VAE-v1.3 \
  --checkpoint-path outputs/train/0000-STDiT3-VACE-FULL-XL-2/epoch10-global_step5820 \
  --reference-path inputs/portrait.png \
  --depth-path inputs/depth.mp4 \
  --save-dir outputs/samples \
  --sample-name example \
  --num-sampling-steps 50 \
  --seed 42
```

[inference.py](inference.py) saves the result to `outputs/samples/example.mp4`. The [default configuration](configs/inference.py) produces 49 frames at 512 × 512 and 24 fps. To check checkpoint loading and video output quickly, set `--num-sampling-steps 1`. Use 50 steps to assess generation quality.

## Training

### Prepare the dataset

Create `data/manifests/train_all.csv` with one row per training example. Use absolute paths or paths relative to the repository root.

```csv
path,depth_path,ref_path,num_frames,height,width
data/rgb/001.mp4,data/depth/001.mp4,data/portraits/001.png,49,512,512
```

Each row pairs an RGB target video (`path`) with a frame-aligned depth video (`depth_path`) and a portrait of the same person (`ref_path`). Prepare both videos at the same frame rate with 49 frames each. The example uses 512 × 512 clips at 24 fps. The loader reads the frame rate from the videos. Training requires no captions.

### Launch training

The default [training configuration](configs/train.py) uses 18 clips per GPU. The following command runs [train.py](train.py) on four GPUs with a global batch of 72 clips for 10 epochs.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py configs/train.py \
  --data-path data/manifests/train_all.csv \
  --ckpt-path ckpts/OpenSora-STDiT-v4 \
  --vae-path ckpts/OpenSora-VAE-v1.3 \
  --outputs outputs/train
```

The sampler drops incomplete batches. For a one-GPU check with the single example above, copy `configs/train.py` to `configs/train_small.py` and change these two settings in the copy.

```python
bucket_config = {"512": {49: (1.0, 1)}}
batch_size = 1
```

This command runs one epoch using the default data and weight paths.

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 train.py configs/train_small.py --epochs 1
```

`bucket_config` controls the number of clips per GPU. When changing the GPU count, set `--nproc_per_node` to the number of visible GPUs and keep `batch_size` equal to the per-GPU batch size times the number of GPUs.

### Save and resume

Training writes a checkpoint after each epoch under `outputs/train/<run>/epoch<N>-global_step<S>/` and keeps the latest five by default. To monitor a run, open `outputs/train/<run>/log.txt` or run `tensorboard --logdir outputs/train`.

To train from an existing checkpoint, add one of these options to the training command.

- `--load <epoch-directory>` restores the model, optimizer, scheduler, sampler and training progress. Set `--epochs` to the desired total number of epochs.
- `--init-checkpoint <epoch-directory>` loads only the model weights and starts a new training run.

To generate a video from a saved epoch, pass the same directory to `--checkpoint-path` in the [inference command](#inference).
