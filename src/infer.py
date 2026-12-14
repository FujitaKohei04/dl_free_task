"""推論（設計書 8 章）。任意サイズの画像を処理し、主線・補助線・重ね合わせを保存する。

  python -m src.infer --ckpt outputs/exp5_unet_aux/best.pt --input data/real_rough --out eval/exp5_real
  python -m src.infer --ckpt ... --input rough.png --out eval/one --binarize
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model
from .utils import ink_to_png, list_images, overlay_main_aux, read_gray, write_png


def load_checkpoint(path: str, device: str = "cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    mcfg = dict(cfg["model"])
    mcfg["encoder_weights"] = None  # 重みはチェックポイントから読む
    model = build_model(mcfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def _window(h: int, w: int, ramp: int) -> np.ndarray:
    """タイルの端ほど小さくなる重み（重なり部分の重み付き平均用）。"""
    def ramp1d(n):
        r = np.ones(n, np.float32)
        k = min(ramp, n // 2)
        if k > 0:
            e = (np.arange(k, dtype=np.float32) + 1) / (k + 1)
            r[:k], r[n - k:] = e, e[::-1]
        return r

    return np.outer(ramp1d(h), ramp1d(w))


@torch.no_grad()
def _forward(model, x01: np.ndarray, device: str, amp: bool, divisor: int) -> np.ndarray:
    h, w = x01.shape
    ph, pw = (-h) % divisor, (-w) % divisor
    x = torch.from_numpy(x01.astype(np.float32))[None, None].to(device)
    if ph or pw:  # 白でパディング（縮小はしない）
        x = F.pad(x, (0, pw, 0, ph), value=1.0)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
        y = model(x)
    return torch.sigmoid(y.float())[0, :, :h, :w].cpu().numpy()


@torch.no_grad()
def predict(model, img01: np.ndarray, device: str = "cuda", amp: bool = True, tile: int = 1024,
            overlap: int = 128, tile_threshold: int = 2048) -> np.ndarray:
    """img01: (H,W) 0〜1 白=1 → (C,H,W) の確率（線=1）。"""
    divisor = getattr(model, "divisor", 32)
    divisor = max(divisor, 32)
    h, w = img01.shape
    if max(h, w) <= tile_threshold:
        return _forward(model, img01, device, amp, divisor)
    tile = max(divisor, tile // divisor * divisor)
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    acc, wsum = None, np.zeros((h, w), np.float32)
    for y0 in ys:
        for x0 in xs:
            y0c, x0c = max(y0, 0), max(x0, 0)
            patch = img01[y0c : y0c + tile, x0c : x0c + tile]
            out = _forward(model, patch, device, amp, divisor)
            win = _window(*patch.shape, overlap)
            if acc is None:
                acc = np.zeros((out.shape[0], h, w), np.float32)
            acc[:, y0c : y0c + patch.shape[0], x0c : x0c + patch.shape[1]] += out * win
            wsum[y0c : y0c + patch.shape[0], x0c : x0c + patch.shape[1]] += win
    return acc / np.maximum(wsum, 1e-6)


def save_outputs(prob: np.ndarray, out_dir: Path, stem: str, binarize: bool = False, threshold: float = 0.5):
    main = prob[0]
    aux = prob[1] if prob.shape[0] > 1 else None
    if binarize:
        main = (main > threshold).astype(np.float32)
        aux = (aux > threshold).astype(np.float32) if aux is not None else None
    write_png(out_dir / f"{stem}_main.png", ink_to_png(main))
    if aux is not None:
        write_png(out_dir / f"{stem}_aux.png", ink_to_png(aux))
    write_png(out_dir / f"{stem}_overlay.png", overlay_main_aux(main, aux))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="画像ファイルまたはフォルダ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--binarize", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--tile_threshold", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    model, cfg = load_checkpoint(args.ckpt, args.device)
    th = args.threshold if args.threshold is not None else cfg.get("eval", {}).get("threshold", 0.5)
    inp = Path(args.input)
    files = [inp] if inp.is_file() else list_images(inp, recursive=True)
    out = Path(args.out)
    for p in files:
        img = read_gray(p).astype(np.float32) / 255.0
        prob = predict(model, img, args.device, not args.no_amp, args.tile, args.overlap, args.tile_threshold)
        rel = p.relative_to(inp).parent if inp.is_dir() else Path(".")
        save_outputs(prob, out / rel, p.stem, args.binarize, th)
        print(f"{p} -> {out / rel / p.stem}_*.png  ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
