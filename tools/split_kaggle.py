"""Kaggle「Anime Sketch Colorization Pair」の前処理（設計書 4.2）。

512x1024 の画像を左右に分け、スケッチ側をグレースケール化・正規化して
data/lineart/{train,val,test}/NNNNNN.png に保存する。

  # 1) まず左右どちらがスケッチか・線の質を目視確認する（eval/preview_raw.png を作るだけ）
  python -m tools.split_kaggle --preview 24
  # 2) 本処理
  python -m tools.split_kaggle --sketch_side right
"""
from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import (deep_update, list_images, load_yaml, put_label, read_color,  # noqa: E402
                       stable_rng, tile_grid, write_png)


def split_halves(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = img.shape[1] // 2
    return img[:, :w], img[:, w : 2 * w]


def saturation(img_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].mean())


def normalize_lineart(gray: np.ndarray, p: dict) -> np.ndarray:
    """背景を白(255)、線を黒寄りにそろえるレベル補正。二値化はしない。"""
    g = gray.astype(np.float32)
    white = max(float(np.percentile(g, p["white_percentile"])), float(p["white_min"]))
    ink = g[g < min(p["ink_thresh"], white - 1)]
    black = float(np.percentile(ink, p["black_percentile"])) if ink.size > 50 else 0.0
    black = min(black, float(p["black_max"]), white - 16)
    x = np.clip((g - black) / max(white - black, 1e-3), 0, 1)
    if p.get("gamma", 1.0) != 1.0:
        x = x ** p["gamma"]
    out = x * 255.0
    out[out >= p["bg_clean"]] = 255.0
    return (out + 0.5).astype(np.uint8)


def quality_stats(norm: np.ndarray, f: dict) -> tuple[float, float]:
    line_ratio = float((norm < f["line_thresh"]).mean())
    dark = (norm < f["dark_thresh"]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (f["fill_kernel"], f["fill_kernel"]))
    fill_ratio = float(cv2.morphologyEx(dark, cv2.MORPH_OPEN, k).mean())
    return line_ratio, fill_ratio


def find_raw(raw_dir: Path) -> dict[str, list[Path]]:
    """raw_dir 以下から train/ と val/ ディレクトリ配下の画像を探す（階層は問わない）。"""
    out = {"train": [], "val": []}
    for p in list_images(raw_dir, recursive=True):
        parts = [s.lower() for s in p.relative_to(raw_dir).parts[:-1]]
        for key in ("train", "val"):
            if key in parts:
                out[key].append(p)
                break
    return out


# ---------------------------------------------------------------- workers
_CFG: dict = {}


def _init(cfg):
    _CFG.update(cfg)


def _detect(path: Path):
    img = read_color(path)
    l, r = split_halves(img)
    return saturation(l), saturation(r), img.shape


def _process(job):
    split, idx, src, side = job
    cfg = _CFG
    img = read_color(src)
    l, r = split_halves(img)
    sk = l if side == "left" else r
    gray = cv2.cvtColor(sk, cv2.COLOR_BGR2GRAY)
    norm = normalize_lineart(gray, cfg["normalize"])
    line_ratio, fill_ratio = quality_stats(norm, cfg["filter"])
    f = cfg["filter"]
    reason = ""
    if line_ratio < f["min_line_ratio"]:
        reason = "blank"
    elif fill_ratio > f["max_fill_ratio"]:
        reason = "fill"
    name = f"{idx:06d}"
    if not reason:
        write_png(Path(cfg["out_root"]) / "lineart" / split / f"{name}.png", norm)
    return dict(split=split, id=name, src=str(src), line_ratio=round(line_ratio, 5),
                fill_ratio=round(fill_ratio, 5), excluded=reason)


# ---------------------------------------------------------------- main
def make_preview(files: list[Path], n: int, out: Path, norm_cfg: dict, seed: int) -> None:
    rng = stable_rng(seed, "preview")
    pick = [files[i] for i in rng.choice(len(files), size=min(n, len(files)), replace=False)]
    tiles = []
    for p in pick:
        img = read_color(p)
        l, r = split_halves(img)
        sl, sr = saturation(l), saturation(r)
        tiles.append(put_label(l, f"L sat={sl:.0f}"))
        tiles.append(put_label(r, f"R sat={sr:.0f}"))
        # 低彩度側を正規化した結果も並べる（線の質の確認用）
        sk = l if sl < sr else r
        norm = normalize_lineart(cv2.cvtColor(sk, cv2.COLOR_BGR2GRAY), norm_cfg)
        tiles.append(put_label(norm, "normalized"))
    grid = tile_grid(tiles, ncol=6)
    write_png(out, grid)
    print(f"preview -> {out} ({len(pick)} images, {grid.shape[1]}x{grid.shape[0]})")
    # 等倍で線の質を見る用に、正規化後の画像を個別にも保存する
    for k, p in enumerate(pick):
        write_png(out.parent / "preview_raw" / f"{k:02d}_{p.stem}.png", tiles[3 * k + 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--raw_dir", default=None)
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--sketch_side", choices=["left", "right", "auto"], default=None)
    ap.add_argument("--preview", type=int, default=0, help="N 枚の確認画像を作って終了")
    ap.add_argument("--limit", type=int, default=0, help="各 split の先頭 N 枚だけ処理（試運転用）")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    full = load_yaml(args.config)
    cfg = deep_update(full["split"], {})
    raw_dir = Path(args.raw_dir or cfg["raw_dir"])
    out_root = Path(args.out_root or full.get("root", "data"))
    side = args.sketch_side or cfg["sketch_side"]
    seed = int(full.get("seed", 0))

    files = find_raw(raw_dir)
    print(f"found: train={len(files['train'])} val={len(files['val'])} in {raw_dir}")
    if not files["train"]:
        sys.exit("train/ 配下に画像が見つからない。--raw_dir を確認すること")

    if args.preview:
        make_preview(files["train"] + files["val"], args.preview, Path("eval/preview_raw.png"),
                     cfg["normalize"], seed)
        return

    if side == "auto":
        rng = stable_rng(seed, "detect")
        allf = files["train"] + files["val"]
        sample = [allf[i] for i in rng.choice(len(allf), size=min(300, len(allf)), replace=False)]
        with Pool(args.workers) as pool:
            res = pool.map(_detect, sample)
        n_left = sum(sl < sr for sl, sr, _ in res)
        shapes = {s for _, _, s in res}
        side = "left" if n_left > len(res) / 2 else "right"
        print(f"auto: 左が低彩度={n_left}/{len(res)} → sketch_side={side}  画像サイズ={shapes}")
        if min(n_left, len(res) - n_left) > 0.05 * len(res):
            print("警告: 判定が割れている。--preview で目視確認し、--sketch_side を明示すること")

    # 配布 train を画像単位で 学習/検証 に分ける（クロップ前）。配布 val はテスト。
    train_files = list(files["train"])
    if args.limit:
        train_files = train_files[: args.limit]
    rng = stable_rng(seed, "split")
    perm = rng.permutation(len(train_files))
    n_val = int(round(len(train_files) * cfg["val_ratio"]))
    val_idx = set(perm[:n_val].tolist())
    tr = [f for i, f in enumerate(train_files) if i not in val_idx]
    va = [f for i, f in enumerate(train_files) if i in val_idx]
    te = files["val"][: args.limit] if args.limit else files["val"]

    jobs = []
    for split, lst in (("train", tr), ("val", va), ("test", te)):
        jobs += [(split, i, p, side) for i, p in enumerate(lst)]

    wcfg = dict(normalize=cfg["normalize"], filter=cfg["filter"], out_root=str(out_root))
    rows = []
    with Pool(args.workers, initializer=_init, initargs=(wcfg,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_process, jobs, chunksize=16)):
            rows.append(r)
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(jobs)}")

    rows.sort(key=lambda r: (r["split"], r["id"]))
    idx_path = out_root / "lineart" / "index.csv"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with open(idx_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for split in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == split]
        ex = [r for r in rs if r["excluded"]]
        lr = np.array([r["line_ratio"] for r in rs if not r["excluded"]] or [0])
        print(f"{split}: kept={len(rs) - len(ex)} excluded={len(ex)} "
              f"(blank={sum(r['excluded'] == 'blank' for r in ex)}, fill={sum(r['excluded'] == 'fill' for r in ex)}) "
              f"line_ratio mean={lr.mean():.4f} median={np.median(lr):.4f}")
    print(f"index -> {idx_path}  (sketch_side={side})")


if __name__ == "__main__":
    main()
