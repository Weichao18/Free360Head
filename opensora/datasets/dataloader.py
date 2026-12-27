import random
from typing import Optional

import numpy as np
import torch
from torch.distributed import ProcessGroup
from torch.utils.data import DataLoader

from .datasets import VariableVideoTextDataset
from .sampler import VariableVideoBatchSampler


def get_seed_worker(seed):
    def seed_worker(worker_id):
        worker_seed = seed
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        random.seed(worker_seed)

    return seed_worker


def prepare_dataloader(
    dataset,
    batch_size=None,
    shuffle=False,
    seed=1024,
    drop_last=False,
    pin_memory=False,
    num_workers=0,
    process_group: Optional[ProcessGroup] = None,
    bucket_config=None,
    num_bucket_build_workers=1,
    prefetch_factor=None,
    **kwargs,
):
    if not isinstance(dataset, VariableVideoTextDataset):
        raise TypeError(f"Unsupported dataset type: {type(dataset)}")
    batch_sampler = VariableVideoBatchSampler(
        dataset,
        bucket_config,
        num_replicas=process_group.size(),
        rank=process_group.rank(),
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
        verbose=True,
        num_bucket_build_workers=num_bucket_build_workers,
    )
    return (
        DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            worker_init_fn=get_seed_worker(seed),
            pin_memory=pin_memory,
            num_workers=num_workers,
            collate_fn=collate_fn_default,
            prefetch_factor=prefetch_factor,
            **kwargs,
        ),
        batch_sampler,
    )


def collate_fn_default(batch):
    valid = [sample for sample in batch if sample is not None]
    if not valid:
        raise ValueError("No readable video pairs in this batch")
    return torch.utils.data.default_collate(valid)
