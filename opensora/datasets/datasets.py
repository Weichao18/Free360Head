import numpy as np
import torch
from PIL import ImageFile

from .utils import get_transforms_image, get_transforms_video, read_file

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_FPS = 120


class VideoTextDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_path=None,
        num_frames=16,
        frame_interval=1,
        image_size=(256, 256),
        transform_name="center",
        tokenize_fn=None,
        bucket_class="Bucket",
        return_path=False,
    ):
        self.data_path = data_path
        self.data = read_file(data_path)
        self.get_text = "text" in self.data.columns
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.image_size = image_size
        self.transforms = {
            "image": get_transforms_image(transform_name, image_size),
            "video": get_transforms_video(transform_name, image_size),
        }
        self.tokenize_fn = tokenize_fn
        self.bucket_class = bucket_class
        self.return_path = return_path

    def __len__(self):
        return len(self.data)


class VariableVideoTextDataset(VideoTextDataset):
    def __init__(
        self,
        data_path=None,
        num_frames=None,
        frame_interval=1,
        image_size=(None, None),
        transform_name=None,
        dummy_text_feature=False,
        tokenize_fn=None,
    ):
        super().__init__(
            data_path, num_frames, frame_interval, image_size, transform_name=None, tokenize_fn=tokenize_fn
        )
        self.transform_name = transform_name
        self.data["id"] = np.arange(len(self.data))
        self.dummy_text_feature = dummy_text_feature

    def get_data_info(self, index):
        T = self.data.iloc[index]["num_frames"]
        H = self.data.iloc[index]["height"]
        W = self.data.iloc[index]["width"]
        return T, H, W

    def get_path(self, index):
        try:
            index, num_frames, height, width = [int(val) for val in index.split("-")]
            return self.data.iloc[index]["path"]
        except Exception as e:
            print(f"data {index}: {e}")
            return index

    def __getitem__(self, index):
        try:
            return self.getitem(index)
        except Exception as e:
            path = self.get_path(index)
            print(f"data {path}: {e}")
            return None
