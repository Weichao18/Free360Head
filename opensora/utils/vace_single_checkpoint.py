import json
from pathlib import Path

import torch


INPUT_WEIGHT = "x_embedder.proj.weight"
INDEX_NAME = "pytorch_model.bin.index.json"


def _checkpoint_index(checkpoint):
    root = Path(checkpoint).expanduser().resolve()
    if root.name == "model":
        root = root.parent
    index_path = root / "model" / INDEX_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Expected a sharded checkpoint model index: {index_path}")
    index = json.loads(index_path.read_text())
    if INPUT_WEIGHT not in index.get("weight_map", {}):
        raise ValueError(f"Checkpoint index does not contain {INPUT_WEIGHT}")
    for shard in set(index["weight_map"].values()):
        path = root / "model" / shard
        if Path(shard).name != shard or not path.is_file():
            raise ValueError(f"Invalid or missing checkpoint shard: {path}")
    return root, index


def _load_shard(path):
    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


def validate_single_condition_checkpoint(checkpoint, channels=16):
    """Check that all shards are present and the input projection has the expected width."""
    root, index = _checkpoint_index(checkpoint)
    shard = root / "model" / index["weight_map"][INPUT_WEIGHT]
    weight = _load_shard(shard)[INPUT_WEIGHT]
    expected = 2 * channels
    if weight.ndim != 5 or weight.shape[1] != expected:
        raise ValueError(
            f"Expected a {expected}-channel input kernel, got {tuple(weight.shape)}"
        )
    return str(root)
