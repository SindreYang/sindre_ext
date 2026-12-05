#!/usr/bin/env bash
# 使用 elos 指定的 AI 虚拟环境；仅从 .bashrc 补充 CUDA 路径。
set -euo pipefail
project="${SINDRE_PROJECT:-/home/elos/project/sindre_ext}"
test -d "$project" || { echo "::error::指定项目目录不存在"; exit 1; }
out="$project/wheels/runner/${GITHUB_RUN_ID:-manual}-${GITHUB_RUN_ATTEMPT:-1}"
mkdir -p "$out"
exec > >(tee -a "$out/native-build.log") 2>&1
exec 9>"$project/wheels/.native-build.lock"
flock -w 120 9 || { echo "::error::已有原生构建正在运行"; exit 1; }
echo "GPU:"
nvidia-smi
df -h "$project"
free -h
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
# 用户明确指定的 AI 虚拟环境，不再扫描其他目录。
py="/home/elos/.venvs/ai/bin/python"
[[ -x "$py" ]] || { echo "::error::指定 AI Python 不存在: $py"; exit 1; }
echo "Checking AI environment: $py"
"$py" -c 'import sys,torch; print("Python",sys.version.split()[0],"Torch",torch.__version__,"CUDA",torch.version.cuda,flush=True); assert sys.version_info[:2]==(3,12), "Python ABI 需要复核"; assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8", "Torch/CUDA 基线需要复核"; assert torch.cuda.is_available(), "CUDA GPU 不可用"'
prefix="$(dirname "$(dirname "$py")")"
mapfile -t rc_toolkits < <(python3 - <<'PY'
import re
from pathlib import Path
rc = Path("/home/elos/.bashrc")
if rc.is_file():
    text = rc.read_text(encoding="utf-8", errors="replace")
    for path in dict.fromkeys(re.findall(r"(?<![\w/])/[\w./-]*cuda(?:[-.]?[0-9]+(?:\.[0-9]+)*)?(?=/bin|/lib64|[\s'\":;]|$)", text, re.I)):
        print(path)
PY
)
export CUDA_HOME=""
for candidate in "${rc_toolkits[@]}" "$prefix" /usr/local/cuda-12.8 /usr/local/cuda; do
  if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]] && "$candidate/bin/nvcc" --version | grep -q 'release 12.8'; then
    export CUDA_HOME="$candidate"
    break
  fi
done
[[ -n "$CUDA_HOME" ]] || { echo "::error::未找到匹配的 CUDA Toolkit 12.8；不自动安装或覆盖系统 Toolkit"; exit 1; }
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;12.0+PTX}"
echo "Selected AI Python=$py CUDA_HOME=$CUDA_HOME ARCH=$TORCH_CUDA_ARCH_LIST"
# 原 AI venv 直接提供 Torch；额外构建依赖只装到独立目录。
# 从 venv 再创建 venv 不一定继承原 venv 的 site-packages，因此使用 --target。
deps="$out/build-deps"
mkdir -p "$deps"
"$py" -m pip install --disable-pip-version-check --target "$deps" "setuptools>=77.0.3" wheel packaging ninja pybind11 scikit-build-core trove-classifiers cmake Cython scipy einops pccm ccimport fire psutil typing_extensions
export PYTHONPATH="$deps"
export PATH="$deps/bin:$PATH"
"$py" -c 'import torch; assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8" and torch.cuda.is_available()'
"$py" scripts/build.py --output "$out" --cache-dir "$project/wheels/.build-cache"
# 临时安装到独立目录，不向 AI venv 写入统一 wheel。
testdir="$out/test-packages"
"$py" -m pip install --no-deps --target "$testdir" "$out"/sindre_ext-*.whl
# 检查真实 cubin/PTX，而不是将构建架构声明当作二进制覆盖证明。
"$py" scripts/audit_cuda_arch.py --root "$testdir" --cuobjdump "$CUDA_HOME/bin/cuobjdump" --output "$out/cuda-arch-report.json" --strict
# 普通运行依赖单独安装，不将 Torch 或其他 CUDA 扩展重复安装到验收目录。
runtime_deps="$out/runtime-deps"
"$py" -m pip install --disable-pip-version-check --target "$runtime_deps" pygltflib
cp tests/native_smoke.py "$out/native_smoke.py"
cd "$out"
export CUMM_DISABLE_JIT=1 SPCONV_DISABLE_JIT=1
export CUMM_CUDA_VERSION=12.8 CUMM_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"
# 独立进程测试两张相同计算能力的 GPU，不修改用户环境。
unset CUMM_INCLUDE_PATH
# 禁止测试修改用户的 FlexGEMM 自动调优缓存。
export FLEX_GEMM_USE_AUTOTUNE_CACHE=0 FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE=0
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$out/flex_gemm-autotune.json"
export TORCH_EXTENSIONS_DIR="$out/torch-extensions"
gpu_failed=0
for device in 0 1; do
  if ! CUDA_VISIBLE_DEVICES="$device" "$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.get_device_capability() in {(8,6),(8,9),(12,0)}'; then
    echo "::error::预期 GPU $device 不可用或不在 RTX 30/40/50 目标架构内"
    gpu_failed=1
    continue
  fi
  echo "GPU smoke device=$device"
  if ! CUDA_VISIBLE_DEVICES="$device" PYTHONPATH="$testdir:$runtime_deps:$deps" "$py" -P native_smoke.py; then
    echo "::error::GPU $device smoke failed"
    gpu_failed=1
  fi
done
exit "$gpu_failed"
