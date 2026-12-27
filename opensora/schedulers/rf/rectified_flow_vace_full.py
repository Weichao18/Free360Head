import torch

from .loss_utils import _extract_into_tensor, mean_flat
from .time_sampler import TimeSampler

# some code are inspired by https://github.com/magic-research/piecewise-rectified-flow/blob/main/scripts/train_perflow.py
# and https://github.com/magic-research/piecewise-rectified-flow/blob/main/src/scheduler_perflow.py


def _unwrap_model(model):
    while hasattr(model, "module") and model.module is not model:
        model = model.module
    return model


def build_null_text_condition(model, batch_size, device, dtype, token_length=1):
    """Build a fixed non-semantic caption compatible with pretrained STDiT."""

    base_model = _unwrap_model(model)
    y_embedding = base_model.y_embedder.y_embedding
    total_tokens = y_embedding.shape[0]
    token_length = int(token_length)
    if token_length < 1 or token_length > total_tokens:
        raise ValueError(f"null_text_token_length must be in [1, {total_tokens}], got {token_length}")

    y = y_embedding[None, None].expand(batch_size, 1, -1, -1).to(device=device, dtype=dtype)
    attention_mask = torch.zeros(batch_size, total_tokens, device=device, dtype=torch.bool)
    attention_mask[:, :token_length] = True
    return y, attention_mask


class VACEFullRFlowScheduler:
    def __init__(
        self,
        num_timesteps=1000,
        num_sampling_steps=10,
        sample_method="uniform",
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        transform_scale=1.0,
        scale_temporal=True,
        uniform_over_threshold=None,
        null_text_token_length=1,
    ):
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.time_sampler = TimeSampler(
            sample_method=sample_method,
            use_discrete_timesteps=use_discrete_timesteps,
            use_timestep_transform=use_timestep_transform,
            transform_scale=transform_scale,
            scale_temporal=scale_temporal,
            uniform_over_threshold=uniform_over_threshold,
        )
        self.null_text_token_length = int(null_text_token_length)

    def training_losses(
        self,
        model,
        x_start,
        model_kwargs=None,
        noise=None,
        mask=None,
        weights=None,
        t=None,
        x_gt=None,
        mask_index=None,
        noise_disable_threshold=None,
        vace_ref_length=0,
        reference_loss_weight=1.0,
    ):
        """
        Compute training losses for a single timestep.
        Arguments format copied from opensora/schedulers/iddpm/gaussian_diffusion.py/training_losses
        Note: t is int tensor and should be rescaled from [0, num_timesteps-1] to [1,0]
        """

        model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
        if "y" in model_kwargs or "mask" in model_kwargs:
            raise ValueError("Pure VACE training does not accept semantic text embeddings or text masks")
        vace_context = model_kwargs.get("vace_context", None)
        if vace_context is None:
            raise ValueError("Pure VACE training requires vace_context for every sample")
        if mask_index is not None and len(mask_index) > 0:
            raise ValueError("Pure VACE training does not use the legacy i2v/v2v mask_index path")

        y_null, text_mask = build_null_text_condition(
            model,
            batch_size=x_start.shape[0],
            device=x_start.device,
            dtype=x_start.dtype,
            token_length=self.null_text_token_length,
        )
        model_kwargs["y"] = y_null
        model_kwargs["mask"] = text_mask

        if t is None:
            t = self.time_sampler.sample(x_start, self.num_timesteps, model_kwargs)
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape

        if noise_disable_threshold is not None:
            no_noise_mask = t > noise_disable_threshold
            x_start[no_noise_mask] = x_gt[no_noise_mask]

        x_t = self.add_noise(x_start, noise, t)
        if mask is not None:
            t0 = torch.zeros_like(t)
            x_t0 = self.add_noise(x_start, noise, t0)
            x_t = torch.where(mask[:, None, :, None, None], x_t, x_t0)

        terms = {}
        model_output = model(x_t, t, **model_kwargs)
        velocity_pred = model_output.chunk(2, dim=1)[0]

        if vace_ref_length > 0 and vace_ref_length >= velocity_pred.shape[2]:
            raise ValueError(
                f"vace_ref_length={vace_ref_length} is invalid for latent length {velocity_pred.shape[2]}"
            )

        x_target = x_gt if x_gt is not None else x_start
        squared_error = (velocity_pred - (x_target - noise)).pow(2)
        if weights is not None:
            weight = _extract_into_tensor(weights, t, x_target.shape)
            squared_error = squared_error * weight

        if vace_ref_length > 0:
            if mask is not None:
                raise ValueError("Head VACE full-sequence loss does not support an additional diffusion mask")
            reference_error = squared_error[:, :, :vace_ref_length]
            video_error = squared_error[:, :, vace_ref_length:]
            reference_weight = float(reference_loss_weight)
            if reference_weight < 0:
                raise ValueError(f"reference_loss_weight must be non-negative, got {reference_weight}")
            video_length = velocity_pred.shape[2] - vace_ref_length
            normalizer = reference_weight * vace_ref_length + video_length
            if normalizer <= 0:
                raise ValueError("Head VACE loss has no positively weighted temporal positions")

            # Weight each group by its number of temporal positions.
            terms["reference_loss"] = mean_flat(reference_error)
            terms["video_loss"] = mean_flat(video_error)
            terms["loss"] = (
                reference_weight * vace_ref_length * terms["reference_loss"]
                + video_length * terms["video_loss"]
            ) / normalizer
        else:
            terms["loss"] = mean_flat(squared_error, mask=mask)

        return terms

    def add_noise(
        self,
        original_samples: torch.FloatTensor,
        noise: torch.FloatTensor,
        timesteps: torch.IntTensor,
    ) -> torch.FloatTensor:
        """
        compatible with diffusers add_noise()
        """
        timepoints = timesteps.float() / self.num_timesteps
        timepoints = 1 - timepoints

        timepoints = timepoints.unsqueeze(1).unsqueeze(1).unsqueeze(1).unsqueeze(1)
        timepoints = timepoints.repeat(1, noise.shape[1], noise.shape[2], noise.shape[3], noise.shape[4])

        return timepoints * original_samples + (1 - timepoints) * noise
