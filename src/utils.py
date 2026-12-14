"""共通ユーティリティ（設定読み込み・画像入出力・乱数）。tools/ と src/ の両方から使う。"""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------- config
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_overrides(items: list[str] | None) -> dict:
    """['train.iters=100', 'model.type=unet'] -> ネストした dict（値は YAML として解釈）。"""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(obj: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path: str | os.PathLike):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- seed
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stable_rng(*keys) -> np.random.Generator:
    """キー（seed, id, variant など）から決まる乱数生成器。再実行しても同じ結果になる。"""
    import hashlib

    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ---------------------------------------------------------------- image io
def list_images(d: str | os.PathLike, recursive: bool = False) -> list[Path]:
    d = Path(d)
    it = d.rglob("*") if recursive else d.glob("*")
    return sorted(p for p in it if p.suffix.lower() in IMG_EXTS and p.is_file())


def read_gray(path: str | os.PathLike) -> np.ndarray:
    """uint8 グレースケール（白=255）。透過 PNG は白背景に合成する。"""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)
        img = rgb.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def read_color(path: str | os.PathLike) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def write_png(path: str | os.PathLike, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"failed to write {path}")


def ink_to_png(prob: np.ndarray) -> np.ndarray:
    """線らしさ（線=1）→ 白背景の uint8 画像。"""
    return ((1.0 - np.clip(prob, 0, 1)) * 255 + 0.5).astype(np.uint8)


def tile_grid(imgs: list[np.ndarray], ncol: int, pad: int = 4, bg: int = 128) -> np.ndarray:
    """同サイズでなくてもよい画像（gray or BGR uint8）を格子状に並べる。"""
    imgs = [cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) if i.ndim == 2 else i for i in imgs]
    nrow = (len(imgs) + ncol - 1) // ncol
    h = max(i.shape[0] for i in imgs)
    w = max(i.shape[1] for i in imgs)
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad, 3), bg, np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, ncol)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y : y + im.shape[0], x : x + im.shape[1]] = im
    return out


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 1, cv2.LINE_AA)
    return img


def overlay_main_aux(main_prob: np.ndarray, aux_prob: np.ndarray | None,
                     aux_color=(0, 120, 255)) -> np.ndarray:
    """主線を黒、補助線を色付き（既定は橙, BGR）で白背景に重ねる。"""
    h, w = main_prob.shape
    out = np.full((h, w, 3), 255.0, np.float32)
    if aux_prob is not None:
        a = np.clip(aux_prob, 0, 1)[..., None]
        out = out * (1 - a) + np.array(aux_color, np.float32) * a
    m = np.clip(main_prob, 0, 1)[..., None]
    out = out * (1 - m)
    return out.clip(0, 255).astype(np.uint8)
