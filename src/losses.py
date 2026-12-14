"""損失関数（設計書 6 章）。モデル出力はロジット。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def line_weight(y: torch.Tensor, alpha: float, r: int) -> torch.Tensor:
    """w = 1 + α · dilate(y > 0.5, r)。線とその周辺を重くする。"""
    m = (y > 0.5).float()
    if r > 0:
        m = F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)
    return 1.0 + alpha * m


def weighted_bce(logit, y, w):
    """画像ごとの重み付き BCE（重みで正規化）。戻り値 (B,)。"""
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w
    return l.flatten(1).sum(1) / w.flatten(1).sum(1)


def soft_dice(p, y, eps=1.0):
    """画像ごとの 1 - Dice。戻り値 (B,)。"""
    inter = (p * y).flatten(1).sum(1)
    denom = p.flatten(1).sum(1) + y.flatten(1).sum(1)
    return 1.0 - (2 * inter + eps) / (denom + eps)


class LineLoss(nn.Module):
    def __init__(self, cfg: dict, out_ch: int):
        super().__init__()
        m = cfg.get("main", {})
        self.main_type = m.get("type", "bce_dice")  # l1 | bce_dice
        self.l_bce, self.l_dice = float(m.get("bce", 1.0)), float(m.get("dice", 1.0))
        self.alpha, self.r = float(m.get("line_weight_alpha", 6)), int(m.get("dilate_r", 1))
        a = cfg.get("aux", {})
        self.aux_alpha = float(a.get("line_weight_alpha", self.alpha))
        self.aux_r = int(a.get("dilate_r", self.r))
        self.aux_weight = float(cfg.get("aux_weight", 0.5)) if out_ch >= 2 else 0.0

    def forward(self, logits, target, has_aux):
        logits = logits.float()
        y0 = target[:, 0:1]
        l0 = logits[:, 0:1]
        p0 = torch.sigmoid(l0)
        logs = {}
        if self.main_type == "l1":
            l_main = (p0 - y0).abs().mean()
        else:
            w0 = line_weight(y0, self.alpha, self.r)
            bce = weighted_bce(l0, y0, w0).mean()
            dice = soft_dice(p0, y0).mean()
            l_main = self.l_bce * bce + self.l_dice * dice
            logs.update(main_bce=bce.item(), main_dice=dice.item())
        logs["main"] = l_main.item()
        loss = l_main
        if self.aux_weight > 0:
            y1 = target[:, 1:2]
            l1 = logits[:, 1:2]
            p1 = torch.sigmoid(l1)
            bce = weighted_bce(l1, y1, line_weight(y1, self.aux_alpha, self.aux_r))
            # 補助線 0 本の画像では Dice が不安定なので BCE のみ
            dice = soft_dice(p1, y1) * has_aux.view(-1)
            l_aux = bce.mean() + dice.sum() / has_aux.sum().clamp(min=1)
            loss = loss + self.aux_weight * l_aux
            logs.update(aux=l_aux.item(), aux_bce=bce.mean().item())
        return loss, logs


# ---------------------------------------------------------------- GAN
def gan_d_loss(d_real, d_fake, kind="lsgan"):
    if kind == "hinge":
        return F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
    return 0.5 * ((d_real - 1) ** 2).mean() + 0.5 * (d_fake ** 2).mean()


def gan_g_loss(d_fake, kind="lsgan"):
    if kind == "hinge":
        return -d_fake.mean()
    return ((d_fake - 1) ** 2).mean()
