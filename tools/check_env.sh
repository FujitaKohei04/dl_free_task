#!/usr/bin/env bash
# 実行サーバーの環境確認。出力をそのまま共有すればよい: bash tools/check_env.sh 2>&1 | tee env_report.txt
echo "== OS";      uname -a; cat /etc/os-release 2>/dev/null | head -2
echo "== CPU/RAM"; nproc; free -g | head -2
echo "== Disk";    df -h . | tail -1
echo "== GPU";     nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1; nvidia-smi 2>&1 | grep -i "cuda version"
echo "== nvcc";    nvcc --version 2>&1 | tail -1
echo "== Tools";   for c in python3 python conda uv pip docker git wget unzip kaggle; do printf "%-8s %s\n" $c "$(command -v $c || echo -)"; done
echo "== Python";  python3 --version
python3 - <<'PY'
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
        print("arch_list", torch.cuda.get_arch_list())
except Exception as e:
    print("torch: not installed", e)
for m in ["numpy", "cv2", "yaml", "torchfile", "segmentation_models_pytorch", "tensorboard"]:
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(m, "-", type(e).__name__)
PY
echo "== Kaggle credentials"; ls ~/.kaggle/kaggle.json 2>&1
echo "== Network"; for u in https://esslab.jp https://www.kaggle.com https://huggingface.co https://download.pytorch.org; do printf "%-32s %s\n" $u "$(curl -s -o /dev/null -w '%{http_code}' -m 10 $u)"; done
