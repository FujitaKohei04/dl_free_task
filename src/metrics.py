"""許容付き F 値（設計書 9.2）。

pred = (p0 > th), gt = (y0 > 0.5)
Precision = |pred ∩ {dt_gt ≤ τ}| / |pred|
Recall    = |gt ∩ {dt_pred ≤ τ}| / |gt|
"""
from __future__ import annotations

import cv2
import numpy as np


def _dist_to(mask: np.ndarray) -> np.ndarray:
    """mask の画素までの距離（mask が空なら無限大）。"""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def tolerant_counts(pred: np.ndarray, gt: np.ndarray, tau: float) -> dict:
    """二値マスク同士の集計値。データセット全体の集計（micro）にも使えるよう個数で返す。"""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp_p = int((pred & (_dist_to(gt) <= tau)).sum())
    tp_r = int((gt & (_dist_to(pred) <= tau)).sum())
    return dict(tp_p=tp_p, n_pred=int(pred.sum()), tp_r=tp_r, n_gt=int(gt.sum()))


def prf(c: dict) -> tuple[float, float, float]:
    """集計値 → (P, R, F)。予測も正解も空なら 1.0 とする。"""
    if c["n_pred"] == 0 and c["n_gt"] == 0:
        return 1.0, 1.0, 1.0
    p = c["tp_p"] / c["n_pred"] if c["n_pred"] else 0.0
    r = c["tp_r"] / c["n_gt"] if c["n_gt"] else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


def tolerant_f(prob: np.ndarray, gt: np.ndarray, tau: float, th: float = 0.5, gt_th: float = 0.5):
    return prf(tolerant_counts(prob > th, gt > gt_th, tau))


def multi_gt_f(prob: np.ndarray, gts: list[np.ndarray], tau: float, th: float = 0.5) -> dict:
    """正解が複数ある場合（SketchBench）。各正解との F の平均と最大。"""
    fs = [tolerant_f(prob, g, tau, th)[2] for g in gts]
    return dict(f_mean=float(np.mean(fs)), f_max=float(np.max(fs)), fs=fs)


def scaled_tau(tau_px: float, shape, ref: int = 512) -> float:
    """τ は 512px 基準。ref<=0 ならそのまま。"""
    return tau_px if ref <= 0 else tau_px * max(shape[:2]) / ref


class FAccumulator:
    """画像ごとの F の平均（macro）と画素数での集計（micro）を両方とる。"""

    def __init__(self):
        self.tot = dict(tp_p=0, n_pred=0, tp_r=0, n_gt=0)
        self.fs: list[float] = []

    def add(self, c: dict) -> float:
        for k in self.tot:
            self.tot[k] += c[k]
        f = prf(c)[2]
        self.fs.append(f)
        return f

    def result(self) -> dict:
        p, r, f = prf(self.tot)
        return dict(P=p, R=r, F_micro=f, F_macro=float(np.mean(self.fs)) if self.fs else 0.0, n=len(self.fs))
