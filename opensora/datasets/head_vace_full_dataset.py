import os
import random

import numpy as np

from opensora.registry import DATASETS

from .datasets import VariableVideoTextDataset
from .read_video import read_video
from .utils import get_transforms_image, get_transforms_video
from torchvision.datasets.folder import pil_loader


@DATASETS.register_module()
class HeadVACEFullVideoDataset(VariableVideoTextDataset):
    """Load a reference image and temporally aligned RGB and depth videos."""

    def __init__(
        self,
        data_path=None,
        num_frames=49,
        frame_interval=1,
        image_size=(None, None),
        transform_name="resize_crop",
        tokenize_fn=None,
        strict_num_frames=True,
    ):
        super().__init__(
            data_path=data_path,
            num_frames=num_frames,
            frame_interval=frame_interval,
            image_size=image_size,
            transform_name=transform_name,
            tokenize_fn=tokenize_fn,
        )
        if "path" not in self.data.columns and "target_path" in self.data.columns:
            self.data["path"] = self.data["target_path"]
        required = {"path", "depth_path", "ref_path", "num_frames", "height", "width"}
        missing = sorted(required.difference(self.data.columns))
        if missing:
            raise ValueError(f"HeadVACE CSV is missing required columns: {missing}")
        if transform_name != "resize_crop":
            raise ValueError("HeadVACEFullVideoDataset currently requires transform_name='resize_crop'")
        self.requested_num_frames = int(num_frames)
        self.strict_num_frames = strict_num_frames

    def _paired_temporal_indices(self, target_len, depth_len, num_frames):
        available = min(target_len, depth_len)
        span = num_frames * self.frame_interval
        if available < span:
            raise ValueError(
                f"Paired videos have only {available} aligned frames, but {span} are required "
                f"for num_frames={num_frames}, frame_interval={self.frame_interval}"
            )
        if self.strict_num_frames and available != span:
            raise ValueError(f"Expected exactly {span} frames, got target={target_len}, depth={depth_len}")
        start = 0 if available == span else random.randint(0, available - span)
        return np.linspace(start, start + span - 1, num_frames, dtype=int)

    def getitem(self, index):
        row_index, num_frames, height, width = [int(val) for val in index.split("-")]
        if self.requested_num_frames is not None and num_frames != self.requested_num_frames:
            raise ValueError(f"HeadVACE expects {self.requested_num_frames} frames, sampler requested {num_frames}")

        sample = self.data.iloc[row_index]
        target_path = sample["path"]
        depth_path = sample["depth_path"]
        ref_path = sample["ref_path"]
        for path in (target_path, depth_path, ref_path):
            if not os.path.isfile(path):
                raise FileNotFoundError(path)

        target_frames, target_info = read_video(target_path, backend="av")
        depth_frames, depth_info = read_video(depth_path, backend="av")
        indices = self._paired_temporal_indices(len(target_frames), len(depth_frames), num_frames)
        target_frames = target_frames[indices].clone()
        depth_frames = depth_frames[indices].clone()

        transform = get_transforms_video("resize_crop", (height, width))
        target = transform(target_frames).permute(1, 0, 2, 3).contiguous()
        depth = transform(depth_frames).permute(1, 0, 2, 3).contiguous()

        ref_transform = get_transforms_image("resize_crop", (height, width))
        reference = ref_transform(pil_loader(ref_path)).unsqueeze(1).contiguous()

        target_fps = target_info.get("video_fps", 24) // self.frame_interval
        depth_fps = depth_info.get("video_fps", target_fps) // self.frame_interval
        if abs(float(target_fps) - float(depth_fps)) > 1e-3:
            raise ValueError(f"Target/depth FPS mismatch: {target_fps} vs {depth_fps}")

        ret = {
            "video": target,
            "depth": depth,
            "reference": reference,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "ar": height / width,
            "fps": target_fps,
            "path": target_path,
            "depth_path": depth_path,
            "ref_path": ref_path,
        }
        if self.get_text:
            ret["text"] = sample["text"]
            if self.tokenize_fn is not None:
                ret.update({k: v.squeeze(0) for k, v in self.tokenize_fn(ret["text"]).items()})
        return ret
