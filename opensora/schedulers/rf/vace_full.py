import torch
from tqdm import tqdm

from opensora.registry import SCHEDULERS

from .rectified_flow_vace_full import VACEFullRFlowScheduler, build_null_text_condition
from .time_sampler import timestep_transform


@SCHEDULERS.register_module("rflow-vace-full")
class VACEFullRFLOW:
    """Rectified flow with a fixed visual condition."""

    def __init__(
        self,
        num_sampling_steps=10,
        num_timesteps=1000,
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        transform_scale=1.0,
        scale_temporal=True,
        **kwargs,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.num_timesteps = num_timesteps
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform
        self.transform_scale = transform_scale
        self.scale_temporal = scale_temporal
        self.scheduler = VACEFullRFlowScheduler(
            num_timesteps=num_timesteps,
            num_sampling_steps=num_sampling_steps,
            use_discrete_timesteps=use_discrete_timesteps,
            use_timestep_transform=use_timestep_transform,
            transform_scale=transform_scale,
            scale_temporal=scale_temporal,
            **kwargs,
        )

    def sample_vace(
        self,
        model,
        z,
        vace_context,
        device,
        additional_args=None,
        progress=True,
    ):
        """Sample one VACE-conditioned branch with no text and no CFG."""

        if z.shape[0] != vace_context.shape[0] or z.shape[2:] != vace_context.shape[2:]:
            raise ValueError(f"Noise/context shape mismatch: {z.shape} vs {vace_context.shape}")

        model_args = {}
        if additional_args is not None:
            model_args.update(additional_args)
        if "y" in model_args or "mask" in model_args:
            raise ValueError("Pure VACE sampling does not accept semantic text embeddings or text masks")
        y_null, text_mask = build_null_text_condition(
            model,
            batch_size=z.shape[0],
            device=z.device,
            dtype=z.dtype,
            token_length=self.scheduler.null_text_token_length,
        )
        model_args["y"] = y_null
        model_args["mask"] = text_mask

        timesteps = [(1.0 - i / self.num_sampling_steps) * self.num_timesteps for i in range(self.num_sampling_steps)]
        if self.use_discrete_timesteps:
            timesteps = [int(round(t)) for t in timesteps]
        timesteps = [torch.tensor([t] * z.shape[0], device=device) for t in timesteps]
        if self.use_timestep_transform:
            if additional_args is None:
                raise ValueError("Timestep transform requires additional_args")
            timesteps = [
                timestep_transform(
                    t,
                    additional_args,
                    scale=self.transform_scale,
                    num_timesteps=self.num_timesteps,
                    scale_temporal=self.scale_temporal,
                )
                for t in timesteps
            ]

        progress_wrap = tqdm if progress else (lambda x: x)
        for i, t in progress_wrap(enumerate(timesteps)):
            velocity = model(
                z,
                t,
                vace_context=vace_context,
                **model_args,
            ).chunk(2, dim=1)[0]
            dt = timesteps[i] - timesteps[i + 1] if i < len(timesteps) - 1 else timesteps[i]
            z = z + velocity * (dt / self.num_timesteps)[:, None, None, None, None]
        return z

    def training_losses(
        self,
        model,
        x_start,
        model_args=None,
        noise=None,
        mask=None,
        weights=None,
        t=None,
        mask_index=None,
        **kwargs,
    ):
        return self.scheduler.training_losses(
            model,
            x_start,
            model_kwargs=model_args,
            noise=noise,
            mask=mask,
            weights=weights,
            t=t,
            mask_index=mask_index,
            **kwargs,
        )
