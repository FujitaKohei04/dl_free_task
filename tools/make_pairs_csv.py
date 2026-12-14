"""評価用のペア CSV（rough,gt）を作る。SketchBench や自作の実ペア用。

GT ファイル名がラフのファイル名（拡張子なし）を含むものを、そのラフの清書とみなす。
SketchBench の実際のフォルダ構成は未確認のため、展開後に --rough_dir / --gt_dir / --match を合わせること。

  python -m tools.make_pairs_csv --rough_dir data/sketchbench/rough --gt_dir data/sketchbench/gt \
      --out data/sketchbench/pairs.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rough_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", choices=["prefix", "contains", "same_name"], default="contains")
    args = ap.parse_args()

    roughs = list_images(args.rough_dir, recursive=True)
    gts = list_images(args.gt_dir, recursive=True)
    out = Path(args.out)
    rows, missing = [], []
    for r in roughs:
        s = r.stem.lower()
        if args.match == "same_name":
            hit = [g for g in gts if g.stem.lower() == s]
        elif args.match == "prefix":
            hit = [g for g in gts if g.stem.lower().startswith(s)]
        else:
            hit = [g for g in gts if s in g.stem.lower()]
        if not hit:
            missing.append(r.name)
        for g in hit:
            rows.append(dict(rough=os.path.relpath(r, out.parent), gt=os.path.relpath(g, out.parent)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rough", "gt"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(roughs)} ラフ / {len(rows)} ペア → {out}")
    if missing:
        print(f"清書が見つからないラフ {len(missing)} 枚: {missing[:10]}")


if __name__ == "__main__":
    main()
