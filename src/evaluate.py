"""評価（設計書 9 章）。許容付き F 値を計算し、CSV と JSON に保存する。

モード 1: 合成テスト（data/rough/test）。自作モデルを通す
  python -m src.evaluate synthetic --ckpt outputs/exp5_unet_aux/best.pt --out eval/exp5_test
モード 2: 予測済み画像（ベースライン等）を合成テストで評価
  python -m src.evaluate synthetic --pred_dir eval/exp0_test --out eval/exp0_test_score
  （pred_dir には {id}_v{k}.png、または {id}_v{k}_main.png が白背景で入っていること）
モード 3: ペア CSV（SketchBench など。正解が複数あってよい）
  python -m src.evaluate pairs --pairs data/sketchbench/pairs.csv --ckpt ... --out eval/exp5_sb
  python -m src.evaluate pairs --pairs data/sketchbench/pairs.csv --pred_dir eval/exp0_sb --out ...
  pairs.csv の列: rough,gt   （同じ rough の行が複数あれば、複数の清書として扱う）
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import make_targets
from .infer import load_checkpoint, predict, save_outputs
from .metrics import FAccumulator, prf, scaled_tau, tolerant_counts
from .utils import list_images, read_gray, save_json


def load_pred(pred_dir: Path, stem: str) -> np.ndarray | None:
    """予測画像（白背景）→ 線らしさ（線=1）。"""
    for name in (f"{stem}_main.png", f"{stem}.png"):
        p = pred_dir / name
        if p.exists():
            return 1.0 - read_gray(p).astype(np.float32) / 255.0
    return None


def load_pred_aux(pred_dir: Path, stem: str) -> np.ndarray | None:
    p = pred_dir / f"{stem}_aux.png"
    return 1.0 - read_gray(p).astype(np.float32) / 255.0 if p.exists() else None


def fit(img: np.ndarray, shape) -> np.ndarray:
    if img.shape[:2] == tuple(shape[:2]):
        return img
    return cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def run_synthetic(args, model, cfg):
    root = Path(args.data_root)
    files = list_images(root / "rough" / args.split)
    if args.variants:
        files = [p for p in files if p.stem.rsplit("_", 1)[-1] in set(args.variants)]
    if args.limit:
        files = files[: args.limit]
    out = Path(args.out)
    acc_m, acc_a = FAccumulator(), FAccumulator()
    rows = []
    for k, p in enumerate(files):
        stem = p.stem
        lid = stem.rsplit("_v", 1)[0]
        line = read_gray(root / "lineart" / args.split / f"{lid}.png")
        ap = root / "aux_mask" / args.split / f"{stem}.png"
        y0, y1 = make_targets(line, read_gray(ap) if ap.exists() else None)
        if model is not None:
            prob = predict(model, read_gray(p).astype(np.float32) / 255.0, args.device, True)
            if k < args.save_n:
                save_outputs(prob, out / "images", stem, threshold=args.threshold)
            p0 = prob[0]
            p1 = prob[1] if prob.shape[0] > 1 else None
        else:
            p0 = load_pred(Path(args.pred_dir), stem)
            if p0 is None:
                continue
            p0 = fit(p0, y0.shape)
            p1 = load_pred_aux(Path(args.pred_dir), stem)
            p1 = fit(p1, y0.shape) if p1 is not None else None
        cm = tolerant_counts(p0 > args.threshold, y0 > 0.5, args.tau)
        row = dict(name=stem, F_main=acc_m.add(cm))
        if p1 is not None:
            row["F_aux"] = acc_a.add(tolerant_counts(p1 > args.threshold, y1 > 0.5, args.tau))
            # 分離の誤り: 補助線の正解画素が主線側に出ている割合 / 主線の正解画素が補助線側に出ている割合
            gt_aux, gt_main = y1 > 0.5, y0 > 0.5
            row["aux_leak_to_main"] = float((p0[gt_aux] > args.threshold).mean()) if gt_aux.any() else np.nan
            row["main_leak_to_aux"] = float((p1[gt_main] > args.threshold).mean()) if gt_main.any() else np.nan
        rows.append(row)
    summary = {"main": acc_m.result()}
    if acc_a.fs:
        summary["aux"] = acc_a.result()
        for k in ("aux_leak_to_main", "main_leak_to_aux"):
            v = np.array([r[k] for r in rows if k in r], float)
            summary[k] = float(np.nanmean(v)) if v.size else None
    return rows, summary


def run_pairs(args, model, cfg):
    groups: dict[str, list[str]] = defaultdict(list)
    base = Path(args.pairs).parent
    with open(args.pairs, newline="") as f:
        for r in csv.DictReader(f):
            groups[r["rough"]].append(r["gt"])
    out = Path(args.out)
    rows = []
    acc = FAccumulator()
    for k, (rough, gts) in enumerate(groups.items()):
        rp = Path(rough) if Path(rough).is_absolute() else base / rough
        stem = rp.stem
        if model is not None:
            img = read_gray(rp).astype(np.float32) / 255.0
            prob = predict(model, img, args.device, True)
            if k < args.save_n:
                save_outputs(prob, out / "images", stem, threshold=args.threshold)
            p0 = prob[0]
        else:
            p0 = load_pred(Path(args.pred_dir), stem)
            if p0 is None:
                print(f"skip (予測なし): {stem}")
                continue
        fs = []
        for g in gts:
            gp = Path(g) if Path(g).is_absolute() else base / g
            y = 1.0 - read_gray(gp).astype(np.float32) / 255.0
            y = fit(y, p0.shape)
            tau = scaled_tau(args.tau, p0.shape, args.tau_ref)
            c = tolerant_counts(p0 > args.threshold, y > 0.5, tau)
            fs.append(prf(c)[2])
            acc.add(c)
        rows.append(dict(name=stem, n_gt=len(gts), F_mean=float(np.mean(fs)), F_max=float(np.max(fs))))
    summary = dict(
        F_mean=float(np.mean([r["F_mean"] for r in rows])) if rows else None,
        F_max=float(np.mean([r["F_max"] for r in rows])) if rows else None,
        micro=acc.result(), n=len(rows),
    )
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synthetic", "pairs"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pred_dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--variants", nargs="*", default=None, help="例: v0（合成テストを 1 バリアントに絞る）")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--tau", type=float, default=None, help="許容距離 px（512px 基準）")
    ap.add_argument("--tau_ref", type=int, default=512, help="pairs モードで τ を max(H,W)/tau_ref 倍する。0 で無効")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_n", type=int, default=50, help="先頭 N 枚の出力画像を保存")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if (args.ckpt is None) == (args.pred_dir is None):
        ap.error("--ckpt と --pred_dir のどちらか一方を指定する")

    model, cfg = (load_checkpoint(args.ckpt, args.device) if args.ckpt else (None, {}))
    ev = cfg.get("eval", {})
    args.tau = args.tau if args.tau is not None else ev.get("tau_px", 2)
    args.threshold = args.threshold if args.threshold is not None else ev.get("threshold", 0.5)

    rows, summary = (run_synthetic if args.mode == "synthetic" else run_pairs)(args, model, cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k))
        with open(out / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    summary.update(tau=args.tau, threshold=args.threshold, ckpt=args.ckpt, pred_dir=args.pred_dir)
    save_json(summary, out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
