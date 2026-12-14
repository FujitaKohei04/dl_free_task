"""Simo-Serra の Torch7 (.t7) モデルを現行 PyTorch に移植して実行する。

配布の simplify.py は torch.utils.serialization.load_lua（PyTorch 0.4.1 まで）に依存するため、
torchfile で重みを読み出し、同じ構造の nn.Sequential を組み立てる。
対応モジュール: Sequential / SpatialConvolution(MM) / SpatialFullConvolution /
SpatialBatchNormalization / ReLU / LeakyReLU / Sigmoid / Tanh / Identity / Dropout

  # 構造確認と 1 枚の変換（配布の simplify.py と同じ処理）
  python -m tools.t7_port models/model_gan.t7 --img test.png --out out.png
  # 毎回 .t7 を解析すると遅いので .pth にキャッシュする（以降は自動でこちらを読む）
  python -m tools.t7_port models/model_pencil1.t7 --cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get(obj, key, default=None):
    # torchfile の dict は未知の属性に None を返すので hasattr では判定できない
    d = obj if isinstance(obj, dict) else obj._obj
    for k in (key, key.encode()):
        if k in d:
            return d[k]
    return default


def _typename(obj) -> str:
    t = obj.torch_typename()
    return (t.decode() if isinstance(t, bytes) else str(t)).split(".")[-1]


def _t(a) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).float()


def _convert(m) -> nn.Module:
    t = _typename(m)
    if t in ("Sequential",):
        return nn.Sequential(*[_convert(s) for s in _get(m, "modules")])
    if t in ("SpatialConvolution", "SpatialConvolutionMM"):
        cin, cout = int(_get(m, "nInputPlane")), int(_get(m, "nOutputPlane"))
        kh, kw = int(_get(m, "kH")), int(_get(m, "kW"))
        conv = nn.Conv2d(cin, cout, (kh, kw), (int(_get(m, "dH")), int(_get(m, "dW"))),
                         (int(_get(m, "padH", 0)), int(_get(m, "padW", 0))), bias=_get(m, "bias") is not None)
        conv.weight.data.copy_(_t(_get(m, "weight")).view(cout, cin, kh, kw))
        if conv.bias is not None:
            conv.bias.data.copy_(_t(_get(m, "bias")))
        return conv
    if t == "SpatialFullConvolution":
        cin, cout = int(_get(m, "nInputPlane")), int(_get(m, "nOutputPlane"))
        kh, kw = int(_get(m, "kH")), int(_get(m, "kW"))
        de = nn.ConvTranspose2d(cin, cout, (kh, kw), (int(_get(m, "dH")), int(_get(m, "dW"))),
                                (int(_get(m, "padH", 0)), int(_get(m, "padW", 0))),
                                output_padding=(int(_get(m, "adjH", 0)), int(_get(m, "adjW", 0))),
                                bias=_get(m, "bias") is not None)
        de.weight.data.copy_(_t(_get(m, "weight")).view(cin, cout, kh, kw))
        if de.bias is not None:
            de.bias.data.copy_(_t(_get(m, "bias")))
        return de
    if t == "SpatialBatchNormalization":
        rm = _t(_get(m, "running_mean"))
        bn = nn.BatchNorm2d(rm.numel(), eps=float(_get(m, "eps", 1e-5)), affine=_get(m, "weight") is not None)
        bn.running_mean.copy_(rm)
        rv = _get(m, "running_var")
        if rv is None:  # 古い Torch7 は running_std = 1/sqrt(var+eps)
            rs = _t(_get(m, "running_std"))
            rv = 1.0 / rs.pow(2) - bn.eps
        bn.running_var.copy_(_t(rv) if not torch.is_tensor(rv) else rv)
        if bn.affine:
            bn.weight.data.copy_(_t(_get(m, "weight")))
            bn.bias.data.copy_(_t(_get(m, "bias")))
        return bn
    if t == "ReLU":
        return nn.ReLU(inplace=True)
    if t == "LeakyReLU":
        return nn.LeakyReLU(float(_get(m, "negval", 0.01)), inplace=True)
    if t == "Sigmoid":
        return nn.Sigmoid()
    if t == "Tanh":
        return nn.Tanh()
    if t in ("Identity", "Dropout", "SpatialDropout"):
        return nn.Identity()
    raise NotImplementedError(f"未対応の Torch7 モジュール: {t}")


class SimoSerraNet(nn.Module):
    """正規化・パディング込みのラッパー。入出力は (B,1,H,W)、0〜1、白=1。"""

    def __init__(self, net: nn.Sequential, mean: float, std: float):
        super().__init__()
        self.net = net
        self.mean, self.std = float(mean), float(std)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        y = (x - self.mean) / self.std
        if ph or pw:  # 配布コードと同じく右・下を複製パディング
            y = F.pad(y, (0, pw, 0, ph), mode="replicate")
        y = self.net(y)
        return y[..., :h, :w].float()


def load_t7(path: str | Path) -> SimoSerraNet:
    path = Path(path)
    cache = path.with_suffix(".pth")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        d = torch.load(cache, map_location="cpu", weights_only=False)
        return SimoSerraNet(d["net"], d["mean"], d["std"]).eval()
    import torchfile

    c = torchfile.load(str(path))
    net = _convert(_get(c, "model"))
    mean, std = _get(c, "mean"), _get(c, "std")
    return SimoSerraNet(net, float(np.asarray(mean).mean()), float(np.asarray(std).mean())).eval()


def save_cache(path: str | Path) -> Path:
    m = load_t7(path)
    out = Path(path).with_suffix(".pth")
    torch.save(dict(net=m.net, mean=m.mean, std=m.std), out)
    return out


def run_on_array(model: SimoSerraNet, img01: np.ndarray, device="cuda", fp16=False) -> np.ndarray:
    """img01: (H,W) float 0〜1 白=1 → 同サイズの出力 (H,W) float。"""
    x = torch.from_numpy(img01.astype(np.float32))[None, None].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device != "cpu"):
        y = model(x)
    return y[0, 0].clamp(0, 1).cpu().numpy()


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.utils import read_gray, write_png

    ap = argparse.ArgumentParser()
    ap.add_argument("t7")
    ap.add_argument("--img")
    ap.add_argument("--out", default="out.png")
    ap.add_argument("--cache", action="store_true", help=".pth キャッシュを作る")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    m = load_t7(args.t7)
    print(m.net)
    print(f"mean={m.mean:.6f} std={m.std:.6f}")
    if args.cache:
        print("cache ->", save_cache(args.t7))
    if args.img:
        m = m.to(args.device)
        y = run_on_array(m, read_gray(args.img) / 255.0, args.device)
        write_png(args.out, y)
        print("out ->", args.out)


if __name__ == "__main__":
    main()
