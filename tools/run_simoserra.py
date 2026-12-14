"""Exp0: Simo-Serra の学習済み清書モデル（model_gan.t7）をフォルダの画像に適用する。

出力は白背景のグレースケール（{stem}.png）。src.evaluate の --pred_dir にそのまま渡せる。

  python -m tools.run_simoserra --input data/rough/test --out eval/exp0_test --limit 500
  python -m tools.run_simoserra --input data/real_rough --out eval/exp0_real
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images, read_gray, write_png  # noqa: E402
from tools.t7_port import load_t7, run_on_array  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/model_gan.t7")
    ap.add_argument("--max_side", type=int, default=0, help=">0 ならこの長辺まで縮小して処理し、元の大きさに戻す")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = load_t7(args.model).to(args.device)
    inp = Path(args.input)
    files = [inp] if inp.is_file() else list_images(inp, recursive=True)
    if args.limit:
        files = files[: args.limit]
    out = Path(args.out)
    for p in files:
        img = read_gray(p).astype(np.float32) / 255.0
        h, w = img.shape
        s = args.max_side / max(h, w) if args.max_side and max(h, w) > args.max_side else 1.0
        x = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s != 1 else img
        y = run_on_array(model, x, args.device, args.fp16)
        if s != 1:
            y = cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC)
        rel = p.relative_to(inp).parent if inp.is_dir() else Path(".")
        write_png(out / rel / f"{p.stem}.png", y)
    print(f"{len(files)} 枚 → {out}")


if __name__ == "__main__":
    main()
