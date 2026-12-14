# ラフ → 線画（主線 + 補助線）変換

設計は [project.md](project.md)。コマンドはすべてリポジトリ直下で実行する。

## 0. 環境構築（実行サーバー）

```bash
bash tools/check_env.sh 2>&1 | tee env_report.txt   # 環境確認

python3 -m venv .venv && . .venv/bin/activate
# torch は CUDA に合わせて入れる（例: CUDA 12.x ドライバ）。https://pytorch.org の指示に従う
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_arch_list())"  # sm_75 が含まれること
```

鉛筆モデル（`.t7`）は `tools/t7_port.py` が `torchfile` で重みを読み出し、現行の PyTorch に移植して動かす。
そのため**生成と学習は同じ環境でよい**（旧 PyTorch 0.4.1 の環境は不要）。

```bash
bash tools/download_models.sh                      # models/*.t7（約 1.6GB、MD5 確認つき）
python -m tools.t7_port models/model_pencil1.t7 --cache   # 任意: .pth にキャッシュして読み込みを速くする
python -m tools.t7_port models/model_pencil2.t7 --cache
python -m tools.t7_port models/model_gan.t7 --cache
```

## 1. データ取得と前処理（設計書 4.2）

```bash
# Kaggle API（~/.kaggle/kaggle.json が必要）。手動でダウンロードして data/raw に展開してもよい
kaggle datasets download -d ktaebum/anime-sketch-colorization-pair -p data/raw --unzip

python -m tools.split_kaggle --preview 24      # eval/preview_raw.png と eval/preview_raw/ を目視
python -m tools.split_kaggle --sketch_side auto   # 左右は彩度で自動判定（結果を表示）。確認後は left/right を明示してよい
```

- `data/raw` 以下の `train/`・`val/` という名前のフォルダを探す（階層は問わない）
- 出力: `data/lineart/{train,val,test}/NNNNNN.png`、`data/lineart/index.csv`（元ファイル名・除外理由）
- 白紙・ベタの除外閾値は `configs/data.yaml` の `split.filter`。除外数が多すぎ／少なすぎなら調整する

## 2. 補助線と鉛筆ラフの生成（設計書 4.3, 4.4）

```bash
# 試作（20〜30 枚）して目視
python -m tools.gen_aux_lines --split train --limit 30
python -m tools.gen_rough_pencil --split train --limit 30 --preview   # eval/preview_rough_train.png

# 全件
python -m tools.gen_aux_lines --split all --workers 8
python -m tools.gen_rough_pencil --split all          # 途中で止めても再実行すれば続きから
# 鉛筆モデルを使わない代替: --backend procedural
```

| 出力 | 内容 |
|---|---|
| `data/aux_layer/{split}/{id}_v{k}.png` | 補助線だけの濃淡画像（鉛筆化の入力。中間ファイル） |
| `data/aux_mask/{split}/{id}_v{k}.png` | 補助線の正解マスク（255=補助線） |
| `data/rough/{split}/{id}_v{k}.png` | 合成ラフ（学習の入力） |
| `data/meta/{split}/{id}_v{k}.json` | 補助線の種類・本数、鉛筆モデル、縮尺 |

## 3. 学習（設計書 7, 10 章）

```bash
python -m src.train --config configs/train_exp1.yaml --dry_run   # 20 iter の動作確認
python -m src.train --config configs/train_exp1.yaml
python -m src.train --config configs/train_exp2.yaml
python -m src.train --config configs/train_exp5.yaml
python -m src.train --config configs/train_exp5.yaml --resume auto          # 中断から再開
python -m src.train --config configs/train_exp5.yaml --set train.batch_size=32 exp_name=exp5_bs32
tensorboard --logdir outputs
```

`outputs/{exp_name}/` に `config.yaml`、`log_train.csv`、`log_val.csv`、`samples/iter_*.png`（固定 8 枚）、
`ckpt_*.pt`、`last.pt`、`best.pt`（検証の主線 F 値が最良）が出る。
ログの `s/it` と `mem` で 1 iter の時間とメモリを確認し、`train.iters` を決める。

| 設定 | 内容 |
|---|---|
| exp1 | 案 A、主線のみ、L1 |
| exp2 | 案 A、主線のみ、重み付き BCE + Dice |
| exp3 | 案 B（smp U-Net, ResNet34, ImageNet 重み）+ 入力解像度の浅いブロック |
| exp4 | exp2 + PatchGAN（20k iter 以降）。exp3 が良ければ `model` を差し替える |
| exp5 | 2ch 出力（主線 + 補助線） |

## 4. 推論・評価（設計書 8, 9 章）

```bash
# 推論（任意サイズ。2048px 超はタイル処理）→ *_main.png, *_aux.png, *_overlay.png
python -m src.infer --ckpt outputs/exp5_unet_aux/best.pt --input data/real_rough --out eval/exp5_real

# 合成テストの許容付き F 値（主線・補助線、補助線の取り違え率）
python -m src.evaluate synthetic --ckpt outputs/exp5_unet_aux/best.pt --out eval/exp5_test

# Exp0: Simo-Serra のベースライン
python -m tools.run_simoserra --input data/rough/test --out eval/exp0_test
python -m src.evaluate synthetic --pred_dir eval/exp0_test --out eval/exp0_test_score
python -m tools.run_simoserra --input data/real_rough --out eval/exp0_real

# SketchBench（展開後のフォルダ構成に合わせて指定する。正解が複数あれば平均と最大を出す）
python -m tools.make_pairs_csv --rough_dir data/sketchbench/<ラフ> --gt_dir data/sketchbench/<清書> --out data/sketchbench/pairs.csv
python -m src.evaluate pairs --pairs data/sketchbench/pairs.csv --ckpt outputs/exp5_unet_aux/best.pt --out eval/exp5_sb

# A/B 比較（左右はランダム。key.csv は回答者に見せない）
python -m tools.make_ab make --rough data/real_rough --a eval/exp0_real --b eval/exp5_real --out eval/ab
python -m tools.make_ab tally --out eval/ab --responses eval/ab/responses/*.csv
```

## 設計書からの補足・変更点

- モデルの出力はロジットで、sigmoid は損失・推論の中でかける（混合精度で BCE を安全に計算するため）
- 補助線レイヤーを鉛筆化の入力として `data/aux_layer/` に保存する（設計書のディレクトリ構成に追加）
- 検証は `data/rough/val` から最大 300 枚（`data.val_max_images`）で行い、`best.pt` は主線の F 値（micro）で選ぶ
- SketchBench など 512px 以外の画像では τ を `max(H,W)/512` 倍する（`--tau_ref 0` で無効）
- データ・モデル・出力は `.gitignore` で Git から除外している（再配布しないため）

## ライセンス

Simo-Serra のモデル（`models/*.t7`）は早稲田大学の非営利研究用ライセンス。成果物も非営利扱いとし、発表資料に出典を明記する。
