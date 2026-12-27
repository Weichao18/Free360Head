import math

import torch


def infer_effective_num_frames(vae, latent_length, image_size, target_num_frames):
    """Adjust the timestep scale for the extra reference latent."""

    height, width = (int(image_size[0]), int(image_size[1]))
    target_num_frames = int(target_num_frames)
    target_latent_length = int(vae.get_latent_size((target_num_frames, height, width))[0])
    if target_latent_length <= 0 or int(latent_length) < target_latent_length:
        raise ValueError(
            f"Invalid target/internal latent lengths: {target_latent_length} -> {latent_length}"
        )

    temporal_reduction = 4
    base_reduced_frames = max(1, (target_num_frames - 1) // temporal_reduction)
    effective_reduced_frames = math.ceil(
        base_reduced_frames * int(latent_length) / target_latent_length
    )
    return effective_reduced_frames * temporal_reduction + 1


def build_head_vace_full_latents(
    z_target,
    z_depth,
    z_ref,
    expected_reference_length=1,
    expected_internal_length=16,
):
    """Prefix the RGB target and depth condition with the same reference latent."""

    tensors = {
        "z_target": z_target,
        "z_depth": z_depth,
        "z_ref": z_ref,
    }
    for name, tensor in tensors.items():
        if tensor.ndim != 5:
            raise ValueError(f"{name} must be a BCTHW tensor, got {tensor.shape}")
    if z_target.shape != z_depth.shape:
        raise ValueError(
            f"Target/depth latent mismatch: {z_target.shape} vs {z_depth.shape}"
        )
    if z_ref.shape[0] != z_target.shape[0] or z_ref.shape[1] != z_target.shape[1]:
        raise ValueError(f"Reference batch/channel mismatch: {z_ref.shape} vs {z_target.shape}")
    if z_ref.shape[-2:] != z_target.shape[-2:]:
        raise ValueError(f"Reference spatial mismatch: {z_ref.shape} vs {z_target.shape}")
    if z_ref.shape[2] != int(expected_reference_length):
        raise ValueError(
            f"Reference VAE output must have T={expected_reference_length}, got T={z_ref.shape[2]}"
        )

    vace_context = torch.cat([z_ref, z_depth], dim=2)
    x_start = torch.cat([z_ref, z_target], dim=2)
    if x_start.shape[2] != int(expected_internal_length):
        raise ValueError(
            f"Head VACE internal latent length must be T={expected_internal_length}, "
            f"got T={x_start.shape[2]}"
        )
    if vace_context.shape[2:] != x_start.shape[2:]:
        raise RuntimeError(f"VCU/target alignment failure: {vace_context.shape} vs {x_start.shape}")
    return x_start, vace_context, z_ref.shape[2]


def strip_full_reference_prefix(latents, reference_length=1):
    if reference_length < 0 or reference_length >= latents.shape[2]:
        raise ValueError(f"Invalid reference length {reference_length} for {latents.shape}")
    return latents[:, :, reference_length:]
