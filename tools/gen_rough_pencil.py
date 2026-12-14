"""鉛筆ラフの生成（設計書 4.4）。gen_aux_lines.py の後に実行する。

meta/{split}/{id}_v{k}.json ごとに:
  1. 線画を縮尺 s（例 0.75/1.0/1.25）で拡大縮小
  2. 鉛筆モデル（pencil1/pencil2）をランダムに選ぶ
  3. 線画 → 鉛筆ラフ
  4. 補助線レイヤーも同じモデルに通し、薄くする
  5. min 合成
  6. 元の縮尺に戻して rough/{split}/{id}_v{k}.png に保存、meta に追記

  python -m tools.gen_rough_pencil --split all                     # 鉛筆モデル
  python -m tools.gen_rough_pencil --split all --backend procedural # 自作劣化のみ
  python -m tools.gen_rough_pencil --split train --limit 30 --preview  # 試作して目視確認
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.augment import procedural_rough  # noqa: E402
from src.utils import (load_json, load_yaml, put_label, read_gray, save_json, stable_rng,  # noqa: E402
                       tile_grid, write_png)


def resize(img: np.ndarray, s: float) -> np.ndarray:
    if s == 1.0:
        return img
    h, w = img.shape
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


class PencilBackend:
    def __init__(self, cfg: dict, device: str):
        import torch

        from tools.t7_port import load_t7, run_on_array

        self.run = run_on_array
        self.device = device
        self.fp16 = bool(cfg.get("fp16", True)) and device != "cpu"
        self.names = list(cfg["pencil_models"])
        self.models = {}
        for n in self.names:
            p = Path(cfg["models_dir"]) / n
            if not p.exists():
                sys.exit(f"{p} がない。README の手順でモデルをダウンロードすること")
            t0 = time.time()
            self.models[n] = load_t7(p).to(device)
            print(f"loaded {n} ({time.time() - t0:.1f}s)")
        torch.backends.cudnn.benchmark = True

    def __call__(self, img01: np.ndarray, model_name: str, rng) -> np.ndarray:
        return self.run(self.models[model_name], img01, self.device, self.fp16)


def make_one(meta: dict, root: Path, split: str, cfg: dict, backend, seed: int) -> dict:
    rid = f"{meta['id']}_{meta['variant']}"
    rng = stable_rng(seed, "rough", split, rid)
    line = read_gray(root / "lineart" / split / f"{meta['id']}.png").astype(np.float32) / 255.0
    aux = read_gray(root / "aux_layer" / split / f"{rid}.png").astype(np.float32) / 255.0
    h, w = line.shape
    s = float(rng.choice(cfg["scales"]))
    fade = float(rng.uniform(*cfg["aux_fade"]))
    has_aux = meta.get("n_aux", 0) > 0

    if isinstance(backend, PencilBackend):
        model = str(rng.choice(backend.names))
        r_main = backend(resize(line, s), model, rng)
        r_aux = backend(resize(aux, s), model, rng) if has_aux else None
    else:
        model = "procedural"
        r_main = procedural_rough(1.0 - resize(line, s), rng)
        r_aux = procedural_rough(1.0 - resize(aux, s), rng, strength=0.7) if has_aux else None
    if r_aux is not None:
        r_aux = 1.0 - (1.0 - r_aux) * fade  # 補助線は薄く
        rough = np.minimum(r_main, r_aux)
    else:
        rough = r_main
    extra = isinstance(backend, PencilBackend) and rng.random() < cfg.get("procedural_after_pencil", 0.0)
    if extra:  # 鉛筆ラフにさらに自作の揺れ・重ね描きを足す
        rough = np.minimum(rough, procedural_rough(1.0 - rough, rng, strength=0.5))
    rough = cv2.resize(rough, (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC) if s != 1.0 else rough
    write_png(root / "rough" / split / f"{rid}.png", np.clip(rough, 0, 1))
    meta.update(model=model, scale=s, aux_fade=round(fade, 3), extra_procedural=bool(extra))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--backend", choices=["pencil", "procedural"], default=None)
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 枚の線画だけ処理")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preview", action="store_true", help="eval/preview_rough_{split}.png を作る")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    rcfg = cfg["rough"]
    root = Path(cfg.get("root", "data"))
    seed = int(cfg.get("seed", 0))
    name = args.backend or rcfg["backend"]
    if name == "pencil":
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        backend = PencilBackend(rcfg, device)
    else:
        backend = "procedural"

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        metas = sorted((root / "meta" / split).glob("*.json"))
        if args.limit:
            ids = sorted({p.stem.rsplit("_v", 1)[0] for p in metas})[: args.limit]
            metas = [p for p in metas if p.stem.rsplit("_v", 1)[0] in set(ids)]
        if not metas:
            print(f"{split}: meta がない。先に gen_aux_lines.py を実行すること")
            continue
        t0, done = time.time(), []
        for k, mp in enumerate(metas):
            out = root / "rough" / split / f"{mp.stem}.png"
            meta = load_json(mp)
            if out.exists() and not args.overwrite and "model" in meta:
                continue
            meta = make_one(meta, root, split, rcfg, backend, seed)
            save_json(meta, mp)
            done.append(mp.stem)
            if (k + 1) % 500 == 0:
                el = time.time() - t0
                print(f"  {split} {k + 1}/{len(metas)}  {el / len(done):.3f}s/枚  残り約 {el / len(done) * (len(metas) - k - 1) / 60:.0f} 分")
        print(f"{split}: {len(done)} 枚生成（{time.time() - t0:.0f}s）")

        if args.preview:
            tiles = []
            for stem in [p.stem for p in metas][:24]:
                lid = stem.rsplit("_v", 1)[0]
                line = read_gray(root / "lineart" / split / f"{lid}.png")
                rough = read_gray(root / "rough" / split / f"{stem}.png")
                mask = read_gray(root / "aux_mask" / split / f"{stem}.png")
                ov = cv2.cvtColor(rough, cv2.COLOR_GRAY2BGR)
                ov[mask > 0] = (0.5 * ov[mask > 0] + [0, 60, 127]).astype(np.uint8)
                m = load_json(root / "meta" / split / f"{stem}.json")
                tiles += [put_label(line, f"{lid} line"),
                          put_label(rough, f"{m['model'][:14]} s={m['scale']}"),
                          put_label(ov, f"aux n={m['n_aux']}")]
            p = Path("eval") / f"preview_rough_{split}.png"
            write_png(p, tile_grid(tiles, ncol=6))
            print("preview ->", p)


if __name__ == "__main__":
    main()
