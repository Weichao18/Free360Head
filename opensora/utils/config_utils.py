import argparse
import json
import os
from glob import glob

from mmengine.config import Config


def parse_configs(training=False):
    mode = "train" if training else "inference"
    parser = argparse.ArgumentParser(description=f"Free360Head {mode}")
    parser.add_argument("config", nargs="?", default=f"configs/{mode}.py")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dtype", choices=["bf16", "fp16"] if training else ["bf16", "fp16", "fp32"])
    parser.add_argument("--vae-path", help="Pretrained Open-Sora VAE directory")
    if training:
        parser.add_argument("--data-path", help="CSV with RGB, depth and reference paths")
        parser.add_argument("--ckpt-path", help="Base STDiT directory")
        parser.add_argument("--outputs")
        parser.add_argument("--lr", type=float)
        parser.add_argument("--warmup-steps", type=int)
        parser.add_argument("--epochs", type=int)
        checkpoints = parser.add_mutually_exclusive_group()
        checkpoints.add_argument("--load", help="Resume a full training checkpoint")
        checkpoints.add_argument("--init-checkpoint", help="Initialize model parameters only")
    else:
        parser.add_argument("--checkpoint-path", help="Checkpoint directory or its model subdirectory")
        parser.add_argument("--reference-path", nargs=1, help="Reference portrait")
        parser.add_argument("--depth-path", help="49-frame depth video")
        parser.add_argument("--num-sampling-steps", type=int)
        parser.add_argument("--save-dir")
        parser.add_argument("--sample-name")
        parser.add_argument("--save-fps", type=int)

    args = vars(parser.parse_args())
    cfg = Config.fromfile(args.pop("config"))
    overrides = {
        "vae_path": ("vae", "from_pretrained"),
        "data_path": ("dataset", "data_path"),
        "ckpt_path": ("model", "from_pretrained"),
        "num_sampling_steps": ("scheduler", "num_sampling_steps"),
    }
    for key, value in args.items():
        if value is None:
            continue
        if key in overrides:
            section, field = overrides[key]
            cfg[section][field] = value
        else:
            cfg[key] = value
    return cfg


def define_experiment_workspace(cfg):
    os.makedirs(cfg.outputs, exist_ok=True)
    experiment_index = len(glob(f"{cfg.outputs}/*"))
    model_name = cfg.model["type"].replace("/", "-")
    exp_name = f"{experiment_index:04d}-{model_name}"
    return exp_name, os.path.join(cfg.outputs, exp_name)


def save_training_config(cfg, experiment_dir):
    with open(os.path.join(experiment_dir, "config.txt"), "w") as f:
        json.dump(cfg, f, indent=4)
