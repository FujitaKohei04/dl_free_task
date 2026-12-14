#!/usr/bin/env bash
# Simo-Serra Sketch Simplification の学習済みモデル（非営利研究用ライセンス）を models/ に取得する
# 出典: https://github.com/bobbens/sketch_simplification/blob/master/download_models.sh
set -euo pipefail
mkdir -p models && cd models
get() { [ -f "$1" ] || wget -q --show-progress -O "$1" "$2"; }
get model_gan.t7     https://esslab.jp/~ess/data/sketch_gan.t7
get model_mse.t7     https://esslab.jp/~ess/data/sketch_mse.t7
get model_pencil1.t7 https://esslab.jp/~ess/data/pencil_artist1.t7
get model_pencil2.t7 https://esslab.jp/~ess/data/pencil_artist2.t7
md5sum -c <<'MD5'
3a5b4088f2490ca4b8140a374e80c878  model_gan.t7
12317df9a0a2a7220629f5f361b45b82  model_mse.t7
33d553ff3a50d6522e79a73002b0025c  model_pencil1.t7
537b3ad9d46b2a82b65883be747a7ba9  model_pencil2.t7
MD5
