import torch
from torch.distributions import LogisticNormal


def extract_hwt(model_kwargs, scale_temporal=True):
    for key in ["height", "width", "num_frames"]:
        assert key in model_kwargs, f"model_kwargs must contain key {key}"
        if isinstance(model_kwargs[key], torch.Tensor) and model_kwargs[key].dtype == torch.float16:
            model_kwargs[key] = model_kwargs[key].float()

    resolution = model_kwargs["height"] * model_kwargs["width"]
    if model_kwargs["num_frames"][0] == 1 or not scale_temporal:
        num_frames = torch.ones_like(model_kwargs["num_frames"])
        is_image = True
    else:
        num_frames = (model_kwargs["num_frames"] - 1) // 4
        is_image = False
    return resolution, num_frames, is_image


def timestep_transform(
    t,
    model_kwargs,
    base_resolution=512 * 512,
    base_num_frames=1,
    scale=1.0,
    num_timesteps=1,
    scale_temporal=True,
    ret_ratio=False,
    uniform_over_threshold=None,
):
    t = t / num_timesteps

    resolution, num_frames, is_image = extract_hwt(model_kwargs, scale_temporal)

    ratio_space = (resolution / base_resolution).sqrt()
    ratio_time = (num_frames / base_num_frames).sqrt()
    ratio = ratio_space * ratio_time
    if not is_image:
        ratio = ratio * scale
    t = ratio * t / (1 + (ratio - 1) * t)

    if uniform_over_threshold is not None and not is_image:
        t_over = t > uniform_over_threshold
        t_resample = torch.rand_like(t) * (1 - uniform_over_threshold) + uniform_over_threshold
        t = t_over * t_resample + ~t_over * t

    t = t * num_timesteps
    if ret_ratio:
        return t, ratio
    return t


class TimeSampler:
    def __init__(
        self,
        sample_method="uniform",
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        transform_scale=1.0,
        scale_temporal=True,
        loc=0.0,
        scale=1.0,
        uniform_over_threshold=None,
    ):
        assert sample_method in ["uniform", "logit-normal"]
        assert (
            sample_method == "uniform" or not use_discrete_timesteps
        ), "Only uniform sampling is supported for discrete timesteps"

        self.sample_method = sample_method
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform
        self.transform_scale = transform_scale
        self.scale_temporal = scale_temporal
        self.uniform_over_threshold = uniform_over_threshold
        if sample_method == "logit-normal":
            self.distribution = LogisticNormal(torch.tensor([loc]), torch.tensor([scale]))
            self.sample_t = lambda x: self.distribution.sample((x.shape[0],))[:, 0].to(x.device)

    def sample(self, x_start, num_timesteps, model_kwargs=None):
        if self.use_discrete_timesteps:
            t = torch.randint(0, num_timesteps, (x_start.shape[0],), device=x_start.device)
        elif self.sample_method == "uniform":
            t = torch.rand((x_start.shape[0],), device=x_start.device) * num_timesteps
        elif self.sample_method == "logit-normal":
            t = self.sample_t(x_start) * num_timesteps

        if not self.use_timestep_transform:
            return t

        t = timestep_transform(
            t,
            model_kwargs,
            scale=self.transform_scale,
            num_timesteps=num_timesteps,
            scale_temporal=self.scale_temporal,
            uniform_over_threshold=self.uniform_over_threshold,
        )

        return t
