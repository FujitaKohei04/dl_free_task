"""A/B 比較用画像の作成と集計（設計書 9.4）。

作成: ラフ・出力 1・出力 2 を横に並べた画像を作る。A/B のどちらを左に置くかはランダムで、
      対応表（key.csv）は回答者に見せない。
  python -m tools.make_ab make --rough data/real_rough --a eval/exp0_real --b eval/exp5_real --out eval/ab
  → eval/ab/images/000.png ...、eval/ab/key.csv（伏せる）、eval/ab/sheet.csv（回答用紙）

集計: 回答者ごとに sheet.csv をコピーして choice 列に L/R を記入したものを集める。
  python -m tools.make_ab tally --out eval/ab --responses eval/ab/responses/*.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images, put_label, read_gray, stable_rng, tile_grid, write_png  # noqa: E402


def find_pred(d: Path, stem: str) -> Path | None:
    for n in (f"{stem}_main.png", f"{stem}.png"):
        if (d / n).exists():
            return d / n
    return None


def make(args):
    out = Path(args.out)
    roughs = list_images(args.rough)
    rng = stable_rng(args.seed, "ab")
    keys, k = [], 0
    for rp in roughs:
        pa, pb = find_pred(Path(args.a), rp.stem), find_pred(Path(args.b), rp.stem)
        if pa is None or pb is None:
            print(f"skip: {rp.stem}（出力がそろっていない）")
            continue
        r = read_gray(rp)
        a, b = read_gray(pa), read_gray(pb)
        a = cv2.resize(a, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA) if a.shape != r.shape else a
        b = cv2.resize(b, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA) if b.shape != r.shape else b
        left_is_a = bool(rng.random() < 0.5)
        L, R = (a, b) if left_is_a else (b, a)
        img = tile_grid([put_label(r, "rough"), put_label(L, "L"), put_label(R, "R")], ncol=3, bg=200)
        if args.max_width and img.shape[1] > args.max_width:
            s = args.max_width / img.shape[1]
            img = cv2.resize(img, (args.max_width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        write_png(out / "images" / f"{k:03d}.png", img)
        keys.append(dict(idx=f"{k:03d}", stem=rp.stem, left="A" if left_is_a else "B"))
        k += 1
    with open(out / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "stem", "left"])
        w.writeheader()
        w.writerows(keys)
    with open(out / "sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "choice"])
        w.writerows([[x["idx"], ""] for x in keys])
    print(f"{k} 組 → {out}/images（A={args.a}, B={args.b}）。key.csv は回答者に見せないこと")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def tally(args):
    out = Path(args.out)
    with open(out / "key.csv", newline="") as f:
        key = {r["idx"]: r for r in csv.DictReader(f)}
    n_b = n = 0
    per_rater = []
    for rp in args.responses:
        kb = kn = 0
        with open(rp, newline="") as f:
            for r in csv.DictReader(f):
                c = (r.get("choice") or "").strip().upper()
                if c not in ("L", "R") or r["idx"].zfill(3) not in key:
                    continue
                left = key[r["idx"].zfill(3)]["left"]
                chose = left if c == "L" else ("B" if left == "A" else "A")
                kb += chose == "B"
                kn += 1
        per_rater.append((rp, kb, kn))
        n_b += kb
        n += kn
    for rp, kb, kn in per_rater:
        print(f"{rp}: B を選んだ割合 {kb}/{kn}")
    lo, hi = wilson(n_b, n)
    print(f"合計: B を選んだ割合 = {n_b}/{n} = {n_b / max(n, 1):.3f}  (95% CI {lo:.3f}–{hi:.3f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--rough", required=True)
    m.add_argument("--a", required=True, help="出力 A（例: ベースライン）")
    m.add_argument("--b", required=True, help="出力 B（例: 自作モデル）")
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--max_width", type=int, default=2400)
    t = sub.add_parser("tally")
    t.add_argument("--out", required=True)
    t.add_argument("--responses", nargs="+", required=True)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else tally(args)


if __name__ == "__main__":
    main()
