#!/usr/bin/env bash
# 仅在明确项目路径下工作；复用用户现有 Conda Torch，不修改原环境。
set -euo pipefail
project="${SINDRE_PROJECT:-/home/elos/project/sindre_ext}"
test -d "$project" || { echo "::error::指定项目目录不存在"; exit 1; }
out="$project/wheels/runner/${GITHUB_RUN_ID:-manual}-${GITHUB_RUN_ATTEMPT:-1}"
mkdir -p "$out"
exec > >(tee -a "$out/native-build.log") 2>&1
exec 9>"$project/wheels/.native-build.lock"
flock -n 9 || { echo "::error::已有原生构建正在运行"; exit 1; }
echo "GPU:"
nvidia-smi
df -h "$project"
free -h
candidates=("$project/.venv/bin/python" "$project/.build-env/cu128/bin/python")
for conda in "$(command -v conda || true)" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" /opt/conda/bin/conda; do
  if [[ -n "$conda" && -x "$conda" ]]; then
    while IFS= read -r prefix; do candidates+=("$prefix/bin/python"); done < <("$conda" env list --json | python3 -c 'import json,sys;print("\n".join(json.load(sys.stdin)["envs"]))')
  fi
done
if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
candidates+=("$(command -v python || true)" "$(command -v python3 || true)")
py=""
for candidate in "${candidates[@]}"; do
  [[ -n "$candidate" && -x "$candidate" ]] || continue
  echo "Checking $candidate"
  if "$candidate" -c 'import sys, torch; assert sys.version_info[:2] == (3,12); assert torch.__version__.split("+")[0]=="2.7.1"; assert torch.version.cuda=="12.8"; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'; then
    py="$candidate"
    break
  fi
done
# 机器没有匹配的 Torch 时，创建项目专用环境，不修改现有 Conda 环境。
managed="$project/.build-env/cu128"
conda_bin="$(command -v conda || true)"
if [[ ! -x "$conda_bin" ]]; then conda_bin=/opt/miniforge3/bin/conda; fi
find_toolkit() {
  local candidate
  for candidate in "${CUDA_HOME:-}" "$1" /usr/local/cuda-12.8 /usr/local/cuda; do
    if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]] && "$candidate/bin/nvcc" --version | grep -q 'release 12.8'; then
      export CUDA_HOME="$candidate"
      return 0
    fi
  done
  return 1
}
if [[ -z "$py" ]]; then
  [[ -x "$conda_bin" ]] || { echo "::error::未找到 Conda"; exit 1; }
  if [[ ! -x "$managed/bin/python" ]]; then
    "$conda_bin" create --yes --prefix "$managed" -c conda-forge python=3.12 pip
  fi
  py="$managed/bin/python"
  "$py" -m pip install --disable-pip-version-check torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
fi
prefix="$(dirname "$(dirname "$py")")"
if ! find_toolkit "$prefix"; then
  [[ -x "$conda_bin" ]] || { echo "::error::CUDA Toolkit 12.8 缺失且 Conda 不可用"; exit 1; }
  # 即使已有匹配 Torch，也只将 Toolkit 安装到专用前缀。
  if [[ ! -x "$managed/bin/python" ]]; then
    "$conda_bin" create --yes --prefix "$managed" -c conda-forge python=3.12 pip
  fi
  "$conda_bin" install --yes --prefix "$managed" -c nvidia/label/cuda-12.8.1 -c conda-forge 'cuda-toolkit=12.8'
  find_toolkit "$managed" || { echo "::error::专用 CUDA Toolkit 安装后 nvcc 仍不可用"; exit 1; }
fi
"$py" -c 'import sys, torch; assert sys.version_info[:2]==(3,12); assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8" and torch.cuda.is_available()'
# 本轮只使用一张显卡进行测试，优先 L40S（GPU 0）。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$py"):$PATH"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="$("$py" -c 'import torch; a,b=torch.cuda.get_device_capability(); print(f"{a}.{b}")')"
echo "Python=$py CUDA_HOME=$CUDA_HOME ARCH=$TORCH_CUDA_ARCH_LIST"
# 隔离构建依赖，保留 Conda 原 Torch 与 CUDA，不升级原环境。
venv="$out/build-venv"
"$py" -m venv --system-site-packages "$venv"
py="$venv/bin/python"
"$py" -m pip install --disable-pip-version-check "setuptools>=77.0.3" wheel packaging ninja pybind11 scikit-build-core trove-classifiers cmake Cython scipy einops pccm ccimport fire psutil typing_extensions
"$py" -c 'import torch; assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8" and torch.cuda.is_available()'
"$py" scripts/build.py --output "$out" --cache-dir "$project/wheels/.build-cache"
# 安装到隔离目录且从 checkout 之外运行，避免覆盖用户环境。
testenv="$out/test-venv"
"$py" -m venv --system-site-packages "$testenv"
"$testenv/bin/python" -m pip install --no-deps "$out"/sindre_ext-*.whl
cp tests/native_smoke.py "$out/native_smoke.py"
cd "$out"
"$testenv/bin/python" -I native_smoke.py
