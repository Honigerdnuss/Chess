# lichess_npz_dataset.py
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset


class LichessNPZDataset(Dataset):
    """
    Loads sharded .npz produced by build_lichess_npz.py.
    Each shard contains:
      X: (N, 13, 8, 8) float32
      y_from, y_to, y_promo: (N,) int64
      y_value: (N,) float32
    """
    def __init__(self, shard_dir: str):
        self.shard_paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shards found in {shard_dir}")

        # index map: global_idx -> (shard_idx, local_idx)
        self.shard_sizes = []
        for p in self.shard_paths:
            with np.load(p) as data:
                n = data["X"].shape[0]
            self.shard_sizes.append(n)

        self.cum_sizes = np.cumsum(self.shard_sizes)
        self.total = int(self.cum_sizes[-1])

        # simple shard cache (avoid reopening npz for every sample)
        self._cache_shard_idx = None
        self._cache_data = None

    def __len__(self):
        return self.total

    def _locate(self, idx: int):
        shard_idx = int(np.searchsorted(self.cum_sizes, idx, side="right"))
        prev = 0 if shard_idx == 0 else int(self.cum_sizes[shard_idx - 1])
        local_idx = idx - prev
        return shard_idx, local_idx

    def _load_shard(self, shard_idx: int):
        if self._cache_shard_idx == shard_idx and self._cache_data is not None:
            return

        path = self.shard_paths[shard_idx]
        data = np.load(path)
        # Keep arrays in memory for this shard; closes file handle after load
        self._cache_data = {
            "X": data["X"],
            "y_from": data["y_from"],
            "y_to": data["y_to"],
            "y_promo": data["y_promo"],
            "y_value": data["y_value"],
        }
        self._cache_shard_idx = shard_idx

    def __getitem__(self, idx: int):
        shard_idx, local_idx = self._locate(idx)
        self._load_shard(shard_idx)
        d = self._cache_data

        X = torch.from_numpy(d["X"][local_idx])                 # float32 (13,8,8)
        y_from = torch.tensor(d["y_from"][local_idx], dtype=torch.long)
        y_to   = torch.tensor(d["y_to"][local_idx], dtype=torch.long)
        y_promo= torch.tensor(d["y_promo"][local_idx], dtype=torch.long)
        y_value= torch.tensor(d["y_value"][local_idx], dtype=torch.float32)

        return X, (y_from, y_to, y_promo), y_value