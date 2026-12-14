"""オンライン拡張（設計書 4.5）と、自作劣化によるラフ合成（4.4 の代替案）。

配列の約束:
  rough : float32 (H,W) 0〜1, 白=1
  main  : float32 (H,W) 0〜1, 線=1（主線の正解）
  aux   : float32 (H,W) 0/1,  補助線=1（補助線の正解）
幾何変換は 3 つに同じものを、見た目の劣化は rough だけにかける。
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_AUG = dict(
    hflip=0.5,
    rotate_deg=5,
    scale=[0.9, 1.1],
    min_line_frac=0.003,      # クロップ内の主線の割合がこれ未満ならクロップをやり直す
    elastic_max_px=3, p_elastic=0.5,
    intensity=[0.6, 1.0], p_intensity=0.8,
    paper_noise=[0.0, 0.06], p_paper=0.5,
    blur_sigma=[0.0, 1.0], p_blur=0.5,
    jpeg_quality=[60, 95], p_jpeg=0.5,
)


# ---------------------------------------------------------------- primitives
def lowfreq_noise(shape, rng, cell: int = 32) -> np.ndarray:
    """平均 0・最大振幅 1 程度の滑らかなノイズ。"""
    h, w = shape
    g = rng.normal(0, 1, size=(h // cell + 2, w // cell + 2)).astype(np.float32)
    n = cv2.resize(g, (w + 2 * cell, h + 2 * cell), interpolation=cv2.INTER_CUBIC)[cell : cell + h, cell : cell + w]
    return n / (np.abs(n).max() + 1e-6)


def elastic(img: np.ndarray, rng, max_px: float, border_value: float = 1.0, cell: int = 32) -> np.ndarray:
    if max_px <= 0:
        return img
    h, w = img.shape
    dx = lowfreq_noise((h, w), rng, cell) * max_px
    dy = lowfreq_noise((h, w), rng, cell) * max_px
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=border_value)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.2:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigma)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


def uni(rng, r):
    return float(rng.uniform(r[0], r[1])) if isinstance(r, (list, tuple)) else float(r)


# ---------------------------------------------------------------- online augmentation
class Augmenter:
    def __init__(self, cfg: dict | None, crop: int | None, train: bool = True):
        self.c = {**DEFAULT_AUG, **(cfg or {})}
        self.crop = crop
        self.train = train

    def geometric(self, rough, main, aux, rng):
        c, H, W = self.c, *rough.shape
        S = self.crop
        for _ in range(6):
            s = uni(rng, c["scale"]) if self.train else 1.0
            a = float(rng.uniform(-c["rotate_deg"], c["rotate_deg"])) if self.train else 0.0
            # 変換後もクロップが画像内に収まりやすい範囲で中心を選ぶ
            half = S / (2 * s)
            cx = rng.uniform(min(half, W / 2), max(W - half, W / 2))
            cy = rng.uniform(min(half, H / 2), max(H - half, H / 2))
            M = cv2.getRotationMatrix2D((cx, cy), a, s)
            M[:, 2] += [S / 2 - cx, S / 2 - cy]
            m = cv2.warpAffine(main, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
            if m.mean() >= c["min_line_frac"]:
                break
        r = cv2.warpAffine(rough, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=1.0)
        x = cv2.warpAffine(aux, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
        x = (x > 0.5).astype(np.float32)
        if self.train and rng.random() < c["hflip"]:
            r, m, x = r[:, ::-1], m[:, ::-1], x[:, ::-1]
        return np.ascontiguousarray(r), np.ascontiguousarray(m), np.ascontiguousarray(x)

    def photometric(self, rough, rng):
        c = self.c
        if rng.random() < c["p_elastic"]:
            rough = elastic(rough, rng, rng.uniform(1.0, c["elastic_max_px"]))
        if rng.random() < c["p_intensity"]:
            ink = (1.0 - rough) * uni(rng, c["intensity"])
            ink = np.clip(ink, 0, 1) ** rng.uniform(0.8, 1.25)
            rough = 1.0 - ink
        if rng.random() < c["p_paper"]:
            amp = uni(rng, c["paper_noise"])
            lf = (lowfreq_noise(rough.shape, rng, cell=int(rng.integers(16, 64))) + 1) * 0.5
            grain = rng.normal(0, amp * 0.3, size=rough.shape).astype(np.float32)
            rough = rough - amp * lf - np.abs(grain)
        if rng.random() < c["p_blur"]:
            rough = gaussian_blur(rough, uni(rng, c["blur_sigma"]))
        rough = np.clip(rough, 0, 1).astype(np.float32)
        if rng.random() < c["p_jpeg"]:
            rough = jpeg(rough, int(uni(rng, c["jpeg_quality"])))
        return rough

    def __call__(self, rough, main, aux, rng):
        if self.crop:
            rough, main, aux = self.geometric(rough, main, aux, rng)
        if self.train:
            rough = self.photometric(rough, rng)
        return rough, main, aux


# ---------------------------------------------------------------- procedural rough（鉛筆モデルの代替）
def _broken(ink: np.ndarray, rng, keep: float) -> np.ndarray:
    """低周波ノイズで線を途切れさせる。keep は残す割合の目安。"""
    n = lowfreq_noise(ink.shape, rng, cell=int(rng.integers(6, 20)))
    thr = np.quantile(n, 1 - keep)
    m = np.clip((n - thr) * 4 + 0.5, 0, 1)
    return ink * m


def _shifted(ink: np.ndarray, rng, max_shift: float) -> np.ndarray:
    h, w = ink.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.normal(0, 0.6), 1 + rng.normal(0, 0.006))
    M[:, 2] += rng.uniform(-max_shift, max_shift, size=2)
    return cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def procedural_rough(line_ink: np.ndarray, rng, strength: float = 1.0) -> np.ndarray:
    """線（線=1）→ 鉛筆ラフ風（白=1）。複数回の重ね描き・途切れ・紙目・揺れで作る。"""
    base = elastic(line_ink, rng, rng.uniform(1.5, 4.0) * strength, border_value=0.0, cell=48)
    if rng.random() < 0.5:
        k = np.ones((2, 2), np.uint8)
        base = cv2.dilate(base, k) if rng.random() < 0.5 else cv2.erode(base, k)
    out = _broken(base, rng, rng.uniform(0.75, 0.95)) * rng.uniform(0.6, 0.95)
    for _ in range(int(rng.integers(1, 4))):  # 重ね描き
        dup = _shifted(base, rng, 3.0 * strength)
        dup = _broken(dup, rng, rng.uniform(0.3, 0.8)) * rng.uniform(0.3, 0.8)
        out = np.maximum(out, dup)
    tex = 1.0 - np.clip(rng.normal(0, 0.25, size=out.shape), 0, 1).astype(np.float32)  # 鉛筆のかすれ
    out = gaussian_blur(out * tex, rng.uniform(0.3, 0.9))
    return np.clip(1.0 - out, 0, 1).astype(np.float32)
