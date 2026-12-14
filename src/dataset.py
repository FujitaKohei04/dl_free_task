"""学習・評価用データセット。

data/rough/{split}/{id}_v{k}.png（入力）
data/lineart/{split}/{id}.png      （主線の正解）
data/aux_mask/{split}/{id}_v{k}.png（補助線の正解）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import Augmenter
from .utils import list_images, read_gray


def make_targets(line_u8: np.ndarray, aux_u8: np.ndarray | None, overlap_thr: float = 0.3):
    """主線: 線画を反転して 0〜1（強弱を残す）。補助線: マスクから主線と重なる部分を除く。"""
    main = 1.0 - line_u8.astype(np.float32) / 255.0
    if aux_u8 is None:
        aux = np.zeros_like(main)
    else:
        aux = ((aux_u8 > 127) & (main <= overlap_thr)).astype(np.float32)
    return main, aux


class RoughLineDataset(Dataset):
    def __init__(self, root: str, split: str, variants: list[str] | None = None, crop: int | None = 256,
                 augment: dict | None = None, train: bool = True, max_items: int = 0, seed: int = 0):
        self.root = Path(root)
        self.split = split
        files = list_images(self.root / "rough" / split)
        if variants:
            vs = set(variants)
            files = [p for p in files if p.stem.rsplit("_", 1)[-1] in vs]
        if max_items and len(files) > max_items:
            idx = np.random.default_rng(seed).choice(len(files), max_items, replace=False)
            files = [files[i] for i in sorted(idx)]
        if not files:
            raise RuntimeError(f"ラフ画像がない: {self.root / 'rough' / split}")
        self.files = files
        self.aug = Augmenter(augment, crop, train)
        self.train = train
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.files)

    def load(self, i):
        p = self.files[i]
        stem = p.stem
        lid = stem.rsplit("_v", 1)[0]
        rough = read_gray(p).astype(np.float32) / 255.0
        line = read_gray(self.root / "lineart" / self.split / f"{lid}.png")
        ap = self.root / "aux_mask" / self.split / f"{stem}.png"
        aux = read_gray(ap) if ap.exists() else None
        main, auxt = make_targets(line, aux)
        return stem, rough, main, auxt

    def __getitem__(self, i):
        stem, rough, main, aux = self.load(i)
        if self.train:
            # torch の乱数はワーカーごとに別 seed で初期化されるので、そこから numpy の乱数を作る
            rng = np.random.default_rng(torch.randint(0, 2**31 - 1, (1,)).item())
        else:
            rng = np.random.default_rng(self.seed + i)
        rough, main, aux = self.aug(rough, main, aux, rng)
        target = np.stack([main, aux], 0)
        return dict(
            rough=torch.from_numpy(rough[None].copy()),
            target=torch.from_numpy(target.copy()),
            has_aux=torch.tensor(float(aux.sum() > 0)),
            name=stem,
        )


class ImageFolder(Dataset):
    """正解なしの画像フォルダ（推論・目視評価用）。"""

    def __init__(self, path: str):
        p = Path(path)
        self.files = [p] if p.is_file() else list_images(p, recursive=True)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.files[i], read_gray(self.files[i]).astype(np.float32) / 255.0
