"""補助線（下書きの構成線・迷い線）の生成（設計書 4.3）。

各線画について 2〜4 個のバリアント v0..v3 を作り、
  data/aux_layer/{split}/{id}_v{k}.png  … 補助線だけを描いた濃淡画像（白背景）。鉛筆化の入力
  data/aux_mask/{split}/{id}_v{k}.png   … 補助線の二値マスク（255=補助線）。正解ラベル
  data/meta/{split}/{id}_v{k}.json      … 補助線の種類・本数など（鉛筆化時に追記される）
を保存する。

  python -m tools.gen_aux_lines --split train
  python -m tools.gen_aux_lines --split all --workers 8
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images, load_yaml, read_gray, save_json, stable_rng, write_png  # noqa: E402

SHIFT = 4  # cv2 のサブピクセル描画用
SCALE = 1 << SHIFT


# ---------------------------------------------------------------- drawing helpers
def jitter_path(pts: np.ndarray, rng, amp: float) -> np.ndarray:
    """点列に滑らかな手ぶれを加える。"""
    if amp <= 0 or len(pts) < 3:
        return pts
    n = len(pts)
    k = max(2, n // 8)
    ctrl = rng.normal(0, amp, size=(k, 2))
    t = np.linspace(0, k - 1, n)
    noise = np.stack([np.interp(t, np.arange(k), ctrl[:, i]) for i in range(2)], 1)
    return pts + noise


def draw_polyline(canvas: np.ndarray, pts: np.ndarray, darkness: float, thickness: int) -> None:
    """canvas（float32, 線=1）に最大値合成で描く。"""
    tmp = np.zeros(canvas.shape, np.uint8)
    p = np.round(pts * SCALE).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(tmp, [p], False, 255, thickness, cv2.LINE_AA, SHIFT)
    np.maximum(canvas, tmp.astype(np.float32) / 255.0 * darkness, out=canvas)


def resample_line(p0, p1, step: float = 2.0) -> np.ndarray:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.linalg.norm(p1 - p0) / step))
    t = np.linspace(0, 1, n)[:, None]
    return p0 * (1 - t) + p1 * t


def bezier(ctrl: np.ndarray, n: int = 100) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    c0, c1, c2, c3 = ctrl
    return (1 - t) ** 3 * c0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * c3


class Ctx:
    """線画の統計（重心・外接矩形）と描画パラメータ。"""

    def __init__(self, line_ink: np.ndarray, cfg: dict, rng):
        self.ink = line_ink
        self.cfg = cfg
        self.rng = rng
        self.h, self.w = line_ink.shape
        m = line_ink > 0.3
        ys, xs = np.nonzero(m)
        if len(xs) < 20:
            ys, xs = np.array([0, self.h - 1]), np.array([0, self.w - 1])
        self.ys, self.xs = ys, xs
        wgt = line_ink[ys, xs] + 1e-6
        self.cx, self.cy = float((xs * wgt).sum() / wgt.sum()), float((ys * wgt).sum() / wgt.sum())
        self.x0, self.x1 = np.percentile(xs, [2, 98])
        self.y0, self.y1 = np.percentile(ys, [2, 98])
        self.bw = max(self.x1 - self.x0, 32.0)
        self.bh = max(self.y1 - self.y0, 32.0)

    def darkness(self):
        return float(self.rng.uniform(*self.cfg["darkness"]))

    def thickness(self):
        lo, hi = self.cfg["thickness"]
        return int(self.rng.integers(lo, hi + 1))

    def stroke(self, canvas, pts, dark=None, thick=None):
        pts = jitter_path(pts, self.rng, self.cfg["jitter_px"])
        draw_polyline(canvas, pts, dark if dark is not None else self.darkness(),
                      thick if thick is not None else self.thickness())


# ---------------------------------------------------------------- stroke generators
def gen_cross(c: Ctx, canvas):
    r = c.rng
    cx = c.cx + r.normal(0, 0.1 * c.bw)
    cy = c.cy + r.normal(0, 0.1 * c.bh)
    th = np.deg2rad(r.normal(0, 10))
    v = np.array([np.sin(th), np.cos(th)])
    hvec = np.array([np.cos(th), -np.sin(th)])
    lv = r.uniform(0.15, 0.45) * c.bh
    c.stroke(canvas, resample_line((cx, cy) - v * lv, (cx, cy) + v * lv))
    single = r.random() < 0.4  # 正中線だけの場合
    if not single:
        lh = r.uniform(0.1, 0.3) * c.bw
        oy = r.uniform(-0.5, 0.5) * lv
        cc = np.array([cx, cy]) + v * oy
        c.stroke(canvas, resample_line(cc - hvec * lh, cc + hvec * lh))
    return dict(type="cross", single=bool(single))


def gen_ellipse(c: Ctx, canvas):
    r = c.rng
    ex = c.cx + r.normal(0, 0.15 * c.bw)
    ey = c.y0 + r.uniform(0.05, 0.4) * c.bh
    a = r.uniform(0.06, 0.2) * max(c.bw, c.bh)
    b = a * r.uniform(0.7, 1.25)
    ang = r.uniform(0, 360)
    start = r.uniform(0, 360)
    sweep = r.uniform(250, 400)  # 360 超は重ね描き
    t = np.deg2rad(np.linspace(start, start + sweep, max(24, int(sweep / 3))))
    pts = np.stack([a * np.cos(t), b * np.sin(t)], 1)
    rot = np.deg2rad(ang)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    pts = pts @ R.T + [ex, ey]
    c.stroke(canvas, pts)
    face_cross = r.random() < 0.3
    if face_cross:  # 顔のアタリの十字
        c.stroke(canvas, resample_line((ex, ey - b), (ex, ey + b)))
        c.stroke(canvas, resample_line((ex - a, ey), (ex + a, ey)))
    return dict(type="ellipse", a=round(a, 1), b=round(b, 1), face_cross=bool(face_cross))


def gen_axis(c: Ctx, canvas):
    r = c.rng
    top = c.y0 + r.uniform(0.0, 0.25) * c.bh
    bot = c.y0 + r.uniform(0.6, 1.05) * c.bh
    xs = c.cx + r.normal(0, 0.12 * c.bw, size=4)
    ys = np.linspace(top, bot, 4) + r.normal(0, 0.03 * c.bh, size=4)
    c.stroke(canvas, bezier(np.stack([xs, ys], 1), n=120))
    return dict(type="axis")


def gen_hesitation(c: Ctx, canvas):
    """線画の一部を少しずらしてコピーした短い線（迷い線）。"""
    r = c.rng
    k = int(r.integers(len(c.xs)))
    px, py = int(c.xs[k]), int(c.ys[k])
    s = int(r.integers(20, 64))
    x0, y0 = max(px - s // 2, 0), max(py - s // 2, 0)
    x1, y1 = min(x0 + s, c.w), min(y0 + s, c.h)
    patch = c.ink[y0:y1, x0:x1].copy()
    # 楕円窓で切り出して「短い線」にする
    hh, ww = patch.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    win = (((xx - ww / 2) / (ww / 2 + 1e-3)) ** 2 + ((yy - hh / 2) / (hh / 2 + 1e-3)) ** 2) < 1
    patch *= win
    if c.rng.random() < 0.6:  # 主線より細く
        patch = cv2.erode(patch, np.ones((2, 2), np.uint8))
    dx, dy = r.uniform(2, 6, size=2) * r.choice([-1, 1], size=2)
    rot = r.normal(0, 4)
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, 1.0)
    M[:, 2] += [x0 + dx, y0 + dy]
    moved = cv2.warpAffine(patch, M, (c.w, c.h), flags=cv2.INTER_LINEAR, borderValue=0)
    np.maximum(canvas, moved * c.darkness(), out=canvas)
    return dict(type="hesitation", size=s, dx=round(float(dx), 1), dy=round(float(dy), 1))


def gen_hatching(c: Ctx, canvas):
    r = c.rng
    hx = c.x0 + r.uniform(0, 1) * c.bw
    hy = c.y0 + r.uniform(0, 1) * c.bh
    th = np.deg2rad(r.choice([r.uniform(20, 70), r.uniform(110, 160)]))
    d = np.array([np.cos(th), np.sin(th)])
    nrm = np.array([-d[1], d[0]])
    n = int(r.integers(4, 11))
    gap = r.uniform(3, 6)
    length = r.uniform(10, 35)
    dark, thick = c.darkness(), 1
    for i in range(n):
        o = np.array([hx, hy]) + nrm * (i - n / 2) * gap + d * r.normal(0, 2)
        L = length * r.uniform(0.7, 1.1)
        c.stroke(canvas, resample_line(o - d * L / 2, o + d * L / 2, step=1.5), dark, thick)
    return dict(type="hatching", n=n)


GENERATORS = dict(cross=gen_cross, ellipse=gen_ellipse, axis=gen_axis,
                  hesitation=gen_hesitation, hatching=gen_hatching)


def make_aux(line_u8: np.ndarray, cfg: dict, rng) -> tuple[np.ndarray, list[dict]]:
    """補助線レイヤー（float32, 線=1）と各ストロークの情報を返す。"""
    ink = 1.0 - line_u8.astype(np.float32) / 255.0
    canvas = np.zeros_like(ink)
    if rng.random() < cfg["p_zero"]:
        return canvas, []
    lo, hi = cfg["n_strokes"]
    n = int(rng.integers(lo, hi + 1))
    names = list(cfg["type_weights"].keys())
    w = np.array([cfg["type_weights"][k] for k in names], float)
    ctx = Ctx(ink, cfg, rng)
    info = []
    for _ in range(n):
        name = names[int(rng.choice(len(names), p=w / w.sum()))]
        info.append(GENERATORS[name](ctx, canvas))
    return canvas, info


# ---------------------------------------------------------------- main
_CFG: dict = {}


def _init(cfg):
    _CFG.update(cfg)


def _process(job):
    split, path = job
    cfg, root, seed = _CFG["aux"], Path(_CFG["root"]), _CFG["seed"]
    stem = path.stem
    rng = stable_rng(seed, "aux", split, stem)
    lo, hi = cfg["n_variants"]
    n_var = int(rng.integers(lo, hi + 1))
    line = None
    for v in range(n_var):
        name = f"{stem}_v{v}"
        meta_p = root / "meta" / split / f"{name}.json"
        if meta_p.exists() and not _CFG["overwrite"]:
            continue
        if line is None:
            line = read_gray(path)
        vrng = stable_rng(seed, "aux", split, stem, v)
        layer, info = make_aux(line, cfg, vrng)
        mask = (layer > cfg["mask_thresh"]).astype(np.uint8) * 255
        write_png(root / "aux_layer" / split / f"{name}.png", (1.0 - layer))
        write_png(root / "aux_mask" / split / f"{name}.png", mask)
        save_json(dict(id=stem, variant=f"v{v}", split=split, n_aux=len(info), aux=info,
                       aux_mask_ratio=round(float((mask > 0).mean()), 5)), meta_p)
    return n_var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    root = Path(cfg.get("root", "data"))
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    wcfg = dict(aux=cfg["aux"], root=str(root), seed=int(cfg.get("seed", 0)), overwrite=args.overwrite)
    for split in splits:
        files = list_images(root / "lineart" / split)
        if args.limit:
            files = files[: args.limit]
        if not files:
            print(f"{split}: 線画がない（{root / 'lineart' / split}）")
            continue
        with Pool(args.workers, initializer=_init, initargs=(wcfg,)) as pool:
            n = sum(pool.imap_unordered(_process, [(split, p) for p in files], chunksize=32))
        print(f"{split}: {len(files)} 枚 → {n} バリアント")


if __name__ == "__main__":
    main()
