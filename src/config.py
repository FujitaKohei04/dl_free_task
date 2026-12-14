"""学習設定の既定値。configs/train_*.yaml はここからの差分だけ書けばよい。"""

DEFAULT = dict(
    exp_name="debug",
    seed=42,
    data=dict(
        root="data",
        crop=256,
        use_aux=True,
        rough_variants=["v0", "v1", "v2", "v3"],
        augment=dict(
            hflip=0.5, rotate_deg=5, scale=[0.9, 1.1], elastic_max_px=3,
            intensity=[0.6, 1.0], blur_sigma=[0.0, 1.0], jpeg_quality=[60, 95],
        ),
        num_workers=6,
        val_max_images=300,   # 検証に使うラフの最大枚数（全件は時間がかかる）
        n_fixed_samples=8,    # 経過観察用の固定画像
    ),
    model=dict(
        type="unet",          # unet | smp_unet
        encoder=None,         # smp_unet のとき: resnet34 | mobilenet_v2 など
        encoder_weights="imagenet",
        in_ch=1,
        out_ch=2,
        base=64,
        down="conv",          # conv（stride 2）| maxpool
        full_res_skip=True,
        full_res_ch=32,
    ),
    loss=dict(
        main=dict(type="bce_dice", bce=1.0, dice=1.0, line_weight_alpha=6, dilate_r=1),
        aux=dict(),           # 空なら main と同じ α, r
        aux_weight=0.5,
        gan_weight=0.0,
        gan_type="lsgan",     # lsgan | hinge
        gan_start_iter=20000,
        d_norm="spectral",    # spectral | instance
    ),
    train=dict(
        batch_size=16,
        amp=True,
        lr=1.0e-3,
        lr_encoder=1.0e-4,
        lr_d=2.0e-4,
        weight_decay=1.0e-4,
        iters=60000,
        warmup=1000,
        min_lr_ratio=0.01,
        freeze_encoder_iters=0,
        freeze_bn=False,      # smp_unet のエンコーダの BatchNorm を固定
        grad_clip=1.0,
        log_every=100,
        sample_every=1000,
        val_every=5000,
        ckpt_every=5000,
    ),
    eval=dict(tau_px=2, threshold=0.5),
)
