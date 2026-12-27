import functools
import json
import operator
import os
import re
import shutil
from glob import glob
from typing import Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from colossalai.booster import Booster
from colossalai.checkpoint_io import GeneralCheckpointIO
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .misc import get_logger


def load_from_sharded_state_dict(model, ckpt_path, model_name="model", strict=False):
    ckpt_io = GeneralCheckpointIO()
    ckpt_io.load_model(model, os.path.join(ckpt_path, model_name), strict=strict)


def model_sharding(model: torch.nn.Module, device=None):
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()
    for _, param in model.named_parameters():
        if device is None:
            device = param.device
        padding_size = (world_size - param.numel() % world_size) % world_size
        if padding_size > 0:
            padding_param = torch.nn.functional.pad(param.data.view(-1), [0, padding_size])
        else:
            padding_param = param.data.view(-1)
        splited_params = padding_param.split(padding_param.numel() // world_size)
        splited_params = splited_params[global_rank]
        param.data = splited_params.to(device)


def model_gathering(model: torch.nn.Module, model_shape_dict: dict, device=None):
    global_rank = dist.get_rank()
    global_size = dist.get_world_size()
    for name, param in model.named_parameters():
        if device is None:
            device = param.device
        all_params = [torch.empty_like(param.data) for _ in range(global_size)]
        dist.all_gather(all_params, param.data, group=dist.group.WORLD)
        if int(global_rank) == 0:
            all_params = torch.cat(all_params)
            param.data = remove_padding(all_params, model_shape_dict[name]).view(model_shape_dict[name]).to(device)
    dist.barrier()


def remove_padding(tensor: torch.Tensor, original_shape: Tuple) -> torch.Tensor:
    return tensor[: functools.reduce(operator.mul, original_shape)]


def record_model_param_shape(model: torch.nn.Module) -> dict:
    param_shape = {}
    for name, param in model.named_parameters():
        param_shape[name] = param.shape
    return param_shape


def adapt_16ch_vae(state_dict):
    if "x_embedder.proj.weight" in state_dict:

        state_dict["x_embedder.proj.weight"] = state_dict["x_embedder.proj.weight"].repeat(1, 4, 1, 1, 1) / 4
        state_dict["x_embedder.proj.bias"] = state_dict["x_embedder.proj.bias"]
        state_dict["final_layer.linear.weight"] = (
            state_dict["final_layer.linear.weight"].reshape(4, 2, 4, -1).repeat(1, 1, 4, 1).reshape(128, -1)
        )
        state_dict["final_layer.linear.bias"] = (
            state_dict["final_layer.linear.bias"].reshape(4, 2, 4).repeat(1, 1, 4).reshape(128)
        )
    return state_dict


def load_from_hf_hub(repo_path, cache_dir):
    repo_id = "/".join(repo_path.split("/")[:-1])
    repo_file = repo_path.split("/")[-1]
    try:
        ckpt_path = hf_hub_download(repo_id=repo_id, filename=repo_file, cache_dir=cache_dir)
        return ckpt_path
    except Exception as e:
        print(f"Error downloading from Hugging Face Hub: {e}")
        return None


def load_checkpoint(
    model,
    ckpt_path,
    save_as_pt=False,
    model_name="model",
    strict=False,
    adapt_16ch=False,
    cache_dir=None,
    device: torch.device | str = "cpu",
):
    if not os.path.exists(ckpt_path):
        get_logger().info(f"Checkpoint not found at {ckpt_path} trying to download from Hugging Face Hub")
        ckpt_path = load_from_hf_hub(ckpt_path, cache_dir)

    get_logger().info(f"Loading checkpoint from {ckpt_path}")

    if ckpt_path.endswith(".safetensors"):
        ckpt = load_file(ckpt_path, device=str(device))
        missing_keys, unexpected_keys = model.load_state_dict(ckpt, strict=strict)
        get_logger().info("Missing keys: %s", missing_keys)
        get_logger().info("Unexpected keys: %s", unexpected_keys)

    elif ckpt_path.endswith(".pt") or ckpt_path.endswith(".pth"):
        state_dict = torch.load(ckpt_path, map_location=device)
        if adapt_16ch:
            state_dict = adapt_16ch_vae(state_dict)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
        get_logger().info("Missing keys: %s", missing_keys)
        get_logger().info("Unexpected keys: %s", unexpected_keys)
    else:
        assert os.path.isdir(ckpt_path), f"Invalid checkpoint path: {ckpt_path}"
        load_from_sharded_state_dict(model, ckpt_path, model_name, strict=strict)
        get_logger().info("Model checkpoint loaded from %s", ckpt_path)
        if save_as_pt:
            save_path = os.path.join(ckpt_path, model_name + "_ckpt.pt")
            torch.save(model.state_dict(), save_path)
            get_logger().info("Model checkpoint saved to %s", save_path)

    return model


def load_json(file_path: str):
    with open(file_path, "r") as f:
        return json.load(f)


def save_json(data, file_path: str):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def _materialize_missing_adam_states(optimizer: Optimizer) -> int:
    """Initialize untouched parameters before the ZeRO writer indexes every Adam state."""

    base_optimizer = getattr(optimizer, "optim", optimizer)
    if not isinstance(base_optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        return 0

    materialized = 0
    for group in base_optimizer.param_groups:
        for param in group["params"]:
            state = base_optimizer.state[param]
            missing_state = len(state) == 0
            if "step" not in state:
                step_device = (
                    param.device if group.get("capturable", False) or group.get("fused", False) else "cpu"
                )
                state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            if "exp_avg_sq" not in state:
                state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            if group.get("amsgrad", False) and "max_exp_avg_sq" not in state:
                state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            materialized += int(missing_state)
    return materialized


def save(
    booster: Booster,
    save_dir: str,
    model: nn.Module = None,
    ema: nn.Module = None,
    optimizer: Optimizer = None,
    lr_scheduler: _LRScheduler = None,
    sampler=None,
    epoch: int = None,
    step: int = None,
    global_step: int = None,
    batch_size: int = None,
):
    save_dir = os.path.join(save_dir, f"epoch{epoch}-global_step{global_step}")
    os.makedirs(os.path.join(save_dir, "model"), exist_ok=True)
    if model is not None:
        booster.save_model(model, os.path.join(save_dir, "model"), shard=True)

    if optimizer is not None:
        materialized = _materialize_missing_adam_states(optimizer)
        if materialized > 0 and (not dist.is_initialized() or dist.get_rank() == 0):
            get_logger().info(
                "Materialized step-zero Adam states for %d parameters before sharded optimizer save",
                materialized,
            )
        booster.save_optimizer(optimizer, os.path.join(save_dir, "optimizer"), shard=True, size_per_shard=4096)
    if lr_scheduler is not None:
        booster.save_lr_scheduler(lr_scheduler, os.path.join(save_dir, "lr_scheduler"))
    if dist.get_rank() == 0:
        running_states = {
            "epoch": epoch,
            "step": step,
            "global_step": global_step,
            "batch_size": batch_size,
        }
        save_json(running_states, os.path.join(save_dir, "running_states.json"))

        if ema is not None:
            torch.save(ema.state_dict(), os.path.join(save_dir, "ema.pt"))

        if sampler is not None:
            torch.save(sampler.state_dict(step), os.path.join(save_dir, "sampler"))
    dist.barrier()
    return save_dir


def load(
    booster: Booster,
    load_dir: str,
    model: nn.Module = None,
    ema: nn.Module = None,
    optimizer: Optimizer = None,
    lr_scheduler: _LRScheduler = None,
    sampler=None,
    is_lora_train: bool = False,
    is_load_both_lora_and_main: bool = False,
    strict: bool = False,
) -> Tuple[int, int, int]:
    assert os.path.exists(load_dir), f"Checkpoint directory {load_dir} does not exist"
    assert os.path.exists(os.path.join(load_dir, "running_states.json")), "running_states.json does not exist"
    running_states = load_json(os.path.join(load_dir, "running_states.json"))
    if model is not None:
        if is_lora_train:
            if is_load_both_lora_and_main:
                booster.load_model(model, os.path.join(load_dir, "lora", "adapter_model.bin"), strict=False)
                booster.load_model(model, os.path.join(load_dir, "model"), strict=False)
            else:
                booster.load_model(model, os.path.join(load_dir, "lora", "adapter_model.bin"), strict=False)
        else:
            booster.load_model(model, os.path.join(load_dir, "model"), strict=strict)
    if ema is not None:
        ema.load_state_dict(
            torch.load(os.path.join(load_dir, "ema.pt"), map_location=torch.device("cpu")),
            strict=False,
        )
    if optimizer is not None:
        booster.load_optimizer(optimizer, os.path.join(load_dir, "optimizer"))
    if lr_scheduler is not None:
        booster.load_lr_scheduler(lr_scheduler, os.path.join(load_dir, "lr_scheduler"))
    if sampler is not None:
        sampler.load_state_dict(torch.load(os.path.join(load_dir, "sampler")))
    dist.barrier()

    return (
        running_states["epoch"],
        running_states["step"],
    )


def rm_checkpoints(
    save_dir: str,
    keep_n_latest: int = 0,
):
    if keep_n_latest <= 0 or dist.get_rank() != 0:
        return
    files = glob(os.path.join(save_dir, "epoch*-global_step*"))
    files = sorted(
        files, key=lambda s: tuple(map(int, re.search(r"epoch(\d+)-global_step(\d+)", s).groups())), reverse=True
    )
    to_remove = files[keep_n_latest:]
    for f in to_remove:
        shutil.rmtree(f)
