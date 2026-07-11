# neural_style/dataset_npy.py
import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset


class NpyDataset(Dataset):
    def __init__(self, root_dir):
        """
        root_dir 内の *_center.npy ファイルのみを対象。
        ファイル名に含まれる整数を基準にソートして読み込みます。
        各 .npy は shape=(H, W, 3), dtype=uint8 または float32 を想定。
        """
        # *_center.npy のみ抽出
        all_files = [
            f for f in os.listdir(root_dir)
            if f.endswith("_center.npy")
        ]
        if len(all_files) == 0:
            raise RuntimeError(f"No *_center.npy files found in {root_dir}")

        # ファイル名に含まれる整数でソート
        def extract_num(fname):
            m = re.search(r"(\d+)_center\.npy", fname)
            return int(m.group(1)) if m else -1

        all_files.sort(key=extract_num)

        self.files = [os.path.join(root_dir, f) for f in all_files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        arr = np.load(self.files[idx])
        if arr.ndim == 2:  # グレースケール → RGB化
            arr = np.repeat(arr[..., None], 3, axis=2)

        # dtype に応じて正規化
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif arr.dtype == np.float32 and arr.max() > 1.0:
            arr = arr / 255.0  # safety check

        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor
