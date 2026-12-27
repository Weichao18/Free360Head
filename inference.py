import os
from pprint import pformat

import colossalai
import torch
import torch.distributed as dist
from colossalai.cluster import DistCoordinator
from mmengine.runner import set_random_seed

from opensora.acceleration.parallel_states import set_sequence_parallel_group
from opensora.datasets import save_sample
from opensora.datasets.aspect import get_image_size, get_num_frames
from opensora.datasets.utils import read_from_path
from opensora.models.stdit.vace_full_condition import (
    build_head_vace_full_latents,
    infer_effective_num_frames,
    strip_full_reference_prefix,
)
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.ckpt_utils import load_checkpoint
from opensora.utils.vace_single_checkpoint import validate_single_condition_checkpoint
from opensora.utils.config_utils import parse_configs
from opensora.utils.inference_utils import prepare_multi_resolution_info, print_memory_usage
from opensora.utils.misc import create_logger, is_distributed, is_main_process, to_torch_dtype


def _resolve_full_checkpoint_path(cfg):
    """Return the checkpoint root expected by ``load_checkpoint``."""

    checkpoint_path = cfg.get("checkpoint_path", None)
    if not checkpoint_path:
        raise ValueError(
            "checkpoint_path is required for inference; point it to "
            "epoch*-global_step*/model (or its epoch checkpoint parent directory)"
        )
    checkpoint_path = os.path.abspath(os.path.expanduser(str(checkpoint_path)))
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Full-FT checkpoint does not exist: {checkpoint_path}")

    if os.path.basename(checkpoint_path) == "model":
        checkpoint_path = os.path.dirname(checkpoint_path)
    model_subdir = os.path.join(checkpoint_path, "model")
    if not os.path.isdir(model_subdir):
        raise FileNotFoundError(f"Full-FT model directory does not exist: {model_subdir}")
    return checkpoint_path


def main():
    torch.set_grad_enabled(False)
    cfg = parse_configs(training=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_distributed():
        colossalai.launch_from_torch({})
        coordinator = DistCoordinator()
        enable_sequence_parallelism = coordinator.world_size > 1
        if enable_sequence_parallelism:
            set_sequence_parallel_group(dist.group.WORLD)
    else:
        enable_sequence_parallelism = False

    set_random_seed(seed=cfg.get("seed", 42))
    logger = create_logger()
    logger.info("Inference configuration:\n%s", pformat(cfg.to_dict()))
    checkpoint_path = _resolve_full_checkpoint_path(cfg)
    validate_single_condition_checkpoint(checkpoint_path)

    num_frames = get_num_frames(cfg.get("num_frames", 49))
    if num_frames != 49:
        raise ValueError(f"This head VACE path is fixed to 49 output frames, got {num_frames}")
    image_size = cfg.get("image_size", None)
    if image_size is None:
        image_size = get_image_size(cfg.get("resolution", "360p"), cfg.get("aspect_ratio", "1:1"))

    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()
    text_encoder_output_dim = int(cfg.get("text_encoder_output_dim", 4096))
    text_encoder_model_max_length = int(cfg.get("text_encoder_model_max_length", 300))
    target_latent_size = vae.get_latent_size((num_frames, *image_size))
    reference_num_frames = cfg.get("vace_reference_num_frames", 1)
    reference_length = cfg.get("vace_reference_length", 1)
    internal_length = cfg.get("vace_internal_length", 16)
    expected_reference_length = vae.get_latent_size((reference_num_frames, *image_size))[0]
    if expected_reference_length != reference_length:
        raise ValueError(
            f"Configured {reference_num_frames} reference frames map to T={expected_reference_length}, "
            f"not configured T={reference_length}"
        )
    if target_latent_size[0] + reference_length != internal_length:
        raise ValueError(
            f"Free360Head model input must have T={internal_length}, "
            f"got T={target_latent_size[0] + reference_length}"
        )
    model_cfg = dict(cfg.model)
    model_cfg["from_pretrained"] = None
    model_cfg["force_huggingface"] = False
    model = (
        build_module(
            model_cfg,
            MODELS,
            input_size=(target_latent_size[0] + reference_length, *target_latent_size[1:]),
            in_channels=vae.out_channels,
            caption_channels=text_encoder_output_dim,
            model_max_length=text_encoder_model_max_length,
            enable_sequence_parallelism=enable_sequence_parallelism,
        )
        .to(device, dtype)
        .eval()
    )
    load_checkpoint(model, checkpoint_path, strict=True)
    logger.info("Loaded checkpoint from %s", checkpoint_path)
    scheduler = build_module(cfg.scheduler, SCHEDULERS)

    reference_path = cfg.get("reference_path", None)
    depth_path = cfg.get("depth_path", None)
    if isinstance(reference_path, (list, tuple)):
        if len(reference_path) != 1:
            raise ValueError("Free360Head inference requires exactly one reference image")
        reference_path = reference_path[0]
    if not reference_path or not depth_path:
        raise ValueError("Both reference_path and depth_path are required")
    reference = read_from_path(reference_path, image_size, transform_name="resize_crop")
    depth = read_from_path(depth_path, image_size, transform_name="resize_crop")
    if reference.shape[1] != 1:
        reference = reference[:, :1]
    if depth.shape[1] != num_frames:
        raise ValueError(f"Depth video must contain exactly {num_frames} frames, got {depth.shape[1]}")

    reference = reference.unsqueeze(0).to(device, dtype)
    if reference.shape[2] != reference_num_frames:
        raise ValueError(
            f"Expected {reference_num_frames} reference frame, got {reference.shape}"
        )
    depth = depth.unsqueeze(0).to(device, dtype)

    z_depth = vae.encode(depth)
    z_ref = vae.encode(reference)
    z_target_placeholder = torch.zeros_like(z_depth)
    x_shape, vace_context, ref_length = build_head_vace_full_latents(
        z_target=z_target_placeholder,
        z_depth=z_depth,
        z_ref=z_ref,
        expected_reference_length=reference_length,
        expected_internal_length=internal_length,
    )
    if z_depth.shape[2] != target_latent_size[0]:
        raise RuntimeError(
            "49-frame VAE latent mismatch: encoded depth has "
            f"T={z_depth.shape[2]}, expected {target_latent_size[0]}"
        )

    generator = torch.Generator(device=device).manual_seed(cfg.get("seed", 42))
    z = torch.randn(x_shape.shape, generator=generator, device=device, dtype=dtype)
    effective_num_frames = infer_effective_num_frames(
        vae,
        latent_length=x_shape.shape[2],
        image_size=image_size,
        target_num_frames=num_frames,
    )
    logger.info(
        "Temporal layout: reference %d frames -> %d latent, "
        "target %d frames -> %d latents, internal T=%d, effective frames=%d",
        reference_num_frames,
        ref_length,
        num_frames,
        target_latent_size[0],
        x_shape.shape[2],
        effective_num_frames,
    )
    model_args = prepare_multi_resolution_info(
        cfg.get("multi_resolution", "STDiT2"),
        1,
        image_size,
        effective_num_frames,
        cfg.get("fps", 24),
        device,
        dtype,
    )
    samples = scheduler.sample_vace(
        model,
        z=z,
        vace_context=vace_context,
        device=device,
        additional_args=model_args,
        progress=cfg.get("verbose", 1) >= 2,
    )

    if is_main_process():
        # Decode only the video positions.
        video_latent = strip_full_reference_prefix(samples, ref_length)
        video = vae.decode(video_latent.to(dtype), num_frames=num_frames).squeeze(0)
        if video.shape[1] != num_frames:
            raise RuntimeError(f"Decoded video has {video.shape[1]} frames, expected {num_frames}")
        save_dir = cfg.get("save_dir", "./outputs/samples")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, cfg.get("sample_name", "free360head"))
        save_path = save_sample(
            video,
            fps=cfg.get("save_fps", cfg.get("fps", 24)),
            save_path=save_path,
            verbose=True,
        )
        logger.info("Saved head VACE result to %s", save_path)
    print_memory_usage("After head VACE inference", device)


if __name__ == "__main__":
    main()
