"""学習（設計書 7 章）。

  python -m src.train --config configs/train_exp1.yaml
  python -m src.train --config configs/train_exp5.yaml --set train.batch_size=32
  python -m src.train --config configs/train_exp5.yaml --resume auto     # last.pt から再開
  python -m src.train --config configs/train_exp1.yaml --dry_run         # 数十 iter の動作確認
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import DEFAULT
from .dataset import RoughLineDataset
from .losses import LineLoss, gan_d_loss, gan_g_loss
from .metrics import FAccumulator, tolerant_counts
from .models import PatchGAN, build_model
from .utils import (deep_update, ink_to_png, load_yaml, overlay_main_aux, parse_overrides, put_label,
                    save_json, save_yaml, set_seed, tile_grid, write_png)


def build_config(path: str | None, overrides: list[str] | None, dry_run: bool = False) -> dict:
    cfg = deep_update(DEFAULT, load_yaml(path) if path else {})
    if not cfg["data"]["use_aux"]:
        cfg["model"]["out_ch"] = 1
    if dry_run:
        cfg = deep_update(cfg, dict(
            exp_name=cfg["exp_name"] + "_dry",
            data=dict(num_workers=0, val_max_images=8, n_fixed_samples=4),
            train=dict(iters=20, warmup=5, log_every=5, sample_every=10, val_every=20, ckpt_every=20,
                       batch_size=min(cfg["train"]["batch_size"], 4)),
        ))
    return deep_update(cfg, parse_overrides(overrides))


def infinite(loader):
    while True:
        yield from loader


def lr_lambda(cfg):
    t = cfg["train"]

    def f(it):
        if it < t["warmup"]:
            return (it + 1) / t["warmup"]
        prog = min(1.0, (it - t["warmup"]) / max(1, t["iters"] - t["warmup"]))
        return t["min_lr_ratio"] + (1 - t["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog))

    return f


def set_bn_eval(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


@torch.no_grad()
def validate(model, ds, device, amp, tau, th, out_ch, batch_size=8) -> dict:
    model.eval()
    acc_main, acc_aux = FAccumulator(), FAccumulator()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    for b in loader:
        x = b["rough"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
            p = torch.sigmoid(model(x).float()).cpu().numpy()
        y = b["target"].numpy()
        for i in range(len(p)):
            acc_main.add(tolerant_counts(p[i, 0] > th, y[i, 0] > 0.5, tau))
            if out_ch > 1:
                acc_aux.add(tolerant_counts(p[i, 1] > th, y[i, 1] > 0.5, tau))
    model.train()
    res = {f"val/main_{k}": v for k, v in acc_main.result().items()}
    if out_ch > 1:
        res.update({f"val/aux_{k}": v for k, v in acc_aux.result().items()})
    return res


@torch.no_grad()
def save_samples(model, samples, device, amp, path: Path, out_ch: int):
    model.eval()
    x = torch.stack([s["rough"] for s in samples]).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
        p = torch.sigmoid(model(x).float()).cpu().numpy()
    model.train()
    tiles = []
    for i, s in enumerate(samples):
        y = s["target"].numpy()
        rough = (s["rough"][0].numpy() * 255).astype(np.uint8)
        pa = p[i, 1] if out_ch > 1 else None
        tiles += [put_label(rough, s["name"]), put_label(ink_to_png(p[i, 0]), "pred main"),
                  put_label(overlay_main_aux(p[i, 0], pa), "pred overlay"),
                  put_label(overlay_main_aux(y[0], y[1]), "gt overlay")]
    write_png(path, tile_grid(tiles, ncol=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="設定の上書き 例: train.iters=1000")
    ap.add_argument("--resume", default=None, help="チェックポイントのパス、または auto（last.pt）")
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = build_config(args.config, args.set, args.dry_run)
    out = Path(args.out_root) / cfg["exp_name"]
    (out / "samples").mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out / "config.yaml")
    set_seed(cfg["seed"])
    device = args.device
    torch.backends.cudnn.benchmark = True
    d, t, L = cfg["data"], cfg["train"], cfg["loss"]
    out_ch = cfg["model"]["out_ch"]
    amp = bool(t["amp"]) and device != "cpu"

    # ---------------- data
    ds_tr = RoughLineDataset(d["root"], "train", d["rough_variants"], d["crop"], d["augment"], train=True,
                             seed=cfg["seed"])
    ds_va = RoughLineDataset(d["root"], "val", d["rough_variants"], crop=None, train=False,
                             max_items=d["val_max_images"], seed=cfg["seed"])
    loader = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True, num_workers=d["num_workers"],
                        pin_memory=device != "cpu", drop_last=True, persistent_workers=d["num_workers"] > 0)
    it_data = infinite(loader)
    samples = [ds_va[i] for i in range(min(d["n_fixed_samples"], len(ds_va)))]
    print(f"train={len(ds_tr)} val={len(ds_va)} out={out}")

    # ---------------- model / optim
    model = build_model(cfg["model"]).to(device)
    groups = model.param_groups()
    for g in groups:
        g["lr"] = t["lr_encoder"] if g["name"] == "encoder" else t["lr"]
    opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
    base_lrs = [g["lr"] for g in opt.param_groups]
    sched_f = lr_lambda(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = LineLoss(L, out_ch)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model={cfg['model']['type']} params={n_params:.1f}M")

    use_gan = L["gan_weight"] > 0
    D = opt_d = scaler_d = None
    if use_gan:
        D = PatchGAN(2, norm=L["d_norm"]).to(device)
        opt_d = torch.optim.Adam(D.parameters(), lr=t["lr_d"], betas=(0.5, 0.999))
        scaler_d = torch.amp.GradScaler("cuda", enabled=amp)

    start, best_f = 0, -1.0
    if args.resume:
        rp = out / "last.pt" if args.resume == "auto" else Path(args.resume)
        if rp.exists():
            ck = torch.load(rp, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"])
            if use_gan and ck.get("D"):
                D.load_state_dict(ck["D"])
                opt_d.load_state_dict(ck["opt_d"])
            start, best_f = ck["iter"], ck.get("best_f", -1.0)
            print(f"resumed from {rp} @ iter {start}")
        else:
            print(f"{rp} がないので最初から学習する")

    def save_ckpt(path, it):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        D=D.state_dict() if D else None, opt_d=opt_d.state_dict() if opt_d else None,
                        iter=it, best_f=best_f, config=cfg), path)

    # ---------------- logging
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))
    except Exception:  # tensorboard が無ければ CSV のみ
        tb = None
    csv_files: dict = {}

    def log(row: dict, it: int, name: str = "train"):
        """TensorBoard と CSV（outputs/{exp}/log_{name}.csv）に記録する。"""
        if tb:
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    tb.add_scalar(k, v, it)
        if name not in csv_files:
            f = open(out / f"log_{name}.csv", "a", newline="")
            w = csv.DictWriter(f, fieldnames=["iter"] + list(row.keys()), extrasaction="ignore")
            if f.tell() == 0:
                w.writeheader()
            csv_files[name] = (f, w)
        f, w = csv_files[name]
        w.writerow({"iter": it, **row})
        f.flush()

    # ---------------- loop
    model.train()
    enc_frozen_bn = t["freeze_bn"] and hasattr(model, "encoder")
    t_data = t_step = 0.0
    meter: dict[str, float] = {}
    n_meter = 0
    tic = time.time()
    for it in range(start, t["iters"]):
        # 学習率（エンコーダ固定期間は encoder の lr=0）
        f = sched_f(it)
        for g, b in zip(opt.param_groups, base_lrs):
            frozen = g.get("name") == "encoder" and it < t["freeze_encoder_iters"]
            g["lr"] = 0.0 if frozen else b * f
        if enc_frozen_bn:
            set_bn_eval(model.encoder)

        t0 = time.time()
        batch = next(it_data)
        x = batch["rough"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        has_aux = batch["has_aux"].to(device, non_blocking=True)
        t1 = time.time()

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss, logs = crit(logits, y, has_aux)

        if use_gan and it >= L["gan_start_iter"]:
            p0 = torch.sigmoid(logits[:, 0:1].float())
            # 判別器の更新
            D.requires_grad_(True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                d_real = D(torch.cat([x, y[:, 0:1]], 1)).float()
                d_fake = D(torch.cat([x, p0.detach()], 1)).float()
            ld = gan_d_loss(d_real, d_fake, L["gan_type"])
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(ld).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            # 生成器の敵対的損失
            D.requires_grad_(False)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                d_g = D(torch.cat([x, p0], 1)).float()
            lg = gan_g_loss(d_g, L["gan_type"])
            loss = loss + L["gan_weight"] * lg
            logs.update(gan_d=ld.item(), gan_g=lg.item())

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if t["grad_clip"]:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        if device != "cpu" and (it + 1) % t["log_every"] == 0:
            torch.cuda.synchronize()
        t2 = time.time()
        t_data += t1 - t0
        t_step += t2 - t1
        logs["loss"] = loss.item()
        for k, v in logs.items():
            meter[k] = meter.get(k, 0.0) + v
        n_meter += 1

        step = it + 1
        if step % t["log_every"] == 0:
            row = {f"train/{k}": v / n_meter for k, v in meter.items()}
            sec_it = (time.time() - tic) / n_meter
            row.update({"lr": opt.param_groups[-1]["lr"], "time/sec_per_iter": sec_it,
                        "time/data": t_data / n_meter, "time/step": t_step / n_meter})
            if device != "cpu":
                row["mem/max_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
            log(row, step)
            eta = sec_it * (t["iters"] - step) / 3600
            print(f"[{step}/{t['iters']}] loss={row['train/loss']:.4f} main={row.get('train/main', 0):.4f} "
                  f"aux={row.get('train/aux', 0):.4f} {sec_it:.3f}s/it (data {t_data / n_meter:.3f}) "
                  f"ETA {eta:.1f}h" + (f" mem={row['mem/max_alloc_gb']:.1f}GB" if 'mem/max_alloc_gb' in row else ""))
            meter, n_meter, t_data, t_step, tic = {}, 0, 0.0, 0.0, time.time()

        if step % t["sample_every"] == 0 or step == 1:
            save_samples(model, samples, device, amp, out / "samples" / f"iter_{step:06d}.png", out_ch)

        if step % t["val_every"] == 0 or step == t["iters"]:
            res = validate(model, ds_va, device, amp, cfg["eval"]["tau_px"], cfg["eval"]["threshold"], out_ch)
            log(res, step, "val")
            print("  " + " ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float)))
            f_main = res["val/main_F_micro"]
            if f_main > best_f:
                best_f = f_main
                save_ckpt(out / "best.pt", step)
                save_json(dict(iter=step, **res), out / "best.json")
                print(f"  best updated: F={best_f:.4f}")

        if step % t["ckpt_every"] == 0 or step == t["iters"]:
            save_ckpt(out / f"ckpt_{step:06d}.pt", step)
            save_ckpt(out / "last.pt", step)
    for f, _ in csv_files.values():
        f.close()
    if tb:
        tb.close()
    print(f"done. best F(main)={best_f:.4f}  → {out}")


if __name__ == "__main__":
    main()
