#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mode=${1:-smoke}
args=()
case "$mode" in
  smoke) args+=(--smoke) ;;
  pilot) ;;
  *) echo "Usage: bash experiments/brainstem/cloud.sh smoke|pilot" >&2; exit 2 ;;
esac

if [[ ${SLA_DEVIN_CLOUD:-} != 1 || $(uname -s) != Linux ]]; then
  echo "Only run in an Ubuntu Devin Cloud GPU session; read CLOUD.md." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null; then
  echo "Attach a T4 and install the NVIDIA driver in the cloud VM first." >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gpu=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)
if [[ $gpu != *T4* ]]; then
  echo "Expected an NVIDIA T4 on device 0, got: $gpu" >&2
  exit 1
fi

root=benchmark-results/brainstem
mkdir -p "$root"
out=$(mktemp -d "$root/${mode}-XXXXXXXX")
echo "Run directory: $out"
exec > >(tee "$out/cloud.log") 2>&1
nvidia-smi
git rev-parse HEAD | tee "$out/commit.txt"
git status --short -- experiments/brainstem | tee "$out/source-status.txt"
if [[ -s $out/source-status.txt ]]; then
  echo "Use a clean, versioned demo source tree." >&2
  exit 1
fi

if [[ ! -x $root/venv/bin/python ]]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.11 --seed "$root/venv"
  else
    python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10-3.12 or uv"'
    python3 -m venv "$root/venv"
  fi
fi
py="$root/venv/bin/python"
"$py" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install -r experiments/brainstem/requirements.txt
"$py" -m pip check
"$py" -m pip freeze > "$out/packages.txt"
"$py" -c 'import torch; assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
"$py" -m unittest discover -s tests -p 'test_brainstem.py' -v
"$py" -m experiments.brainstem.run generate "$out" "${args[@]}"
"$py" -m experiments.brainstem.run run "$out" "${args[@]}"
"$py" -m experiments.brainstem.run replay "$out"
echo "Finished: $out/REPORT.md"
