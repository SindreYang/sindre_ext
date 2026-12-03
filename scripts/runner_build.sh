#!/usr/bin/env bash
# 通过 .bashrc 定位 elos 的 AI 环境，只读取路径，不执行或打印其他配置。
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
# 不 source .bashrc，防止执行交互式命令。只解析指向 AI .venv 的路径。
mapfile -t rc_venvs < <(python3 - <<'PY'
import re
from pathlib import Path
home = Path("/home/elos")
rc = home / ".bashrc"
if rc.is_file():
    text = rc.read_text(encoding="utf-8", errors="replace")
    for raw in dict.fromkeys(re.findall(r"(?:/home/elos/|~/|\$HOME/|\$\{HOME\}/)[\w./-]*?\.venv\b", text)):
        raw = raw.replace("${HOME}", str(home)).replace("$HOME", str(home)).replace("~/", str(home)+"/", 1)
        path = Path(raw)
        if "ai" in [part.lower() for part in path.parts]:
            print(path / "bin/python")
PY
)
# 只搜索 elos 自有目录，不进入缓存、Git、模型数据和 runner 工作树。
mapfile -t found_venvs < <(find /home/elos -maxdepth 6 \( -name .cache -o -name .git -o -name _work -o -name node_modules -o -name datasets -o -name .build-env \) -prune -o -iname ai -type d -print 2>/dev/null | while IFS= read -r dir; do
  if [[ -x "$dir/.venv/bin/python" ]]; then printf '%s\n' "$dir/.venv/bin/python"; fi
done)
candidates=("${rc_venvs[@]}" /home/elos/ai/.venv/bin/python /home/elos/project/ai/.venv/bin/python "${found_venvs[@]}")
echo "AI venv filesystem candidates:"
printf '  %s\n' "${found_venvs[@]}"
echo "AI venv paths extracted from .bashrc:"
printf '  %s\n' "${rc_venvs[@]}"
py=""
for candidate in "${candidates[@]}"; do
  [[ -x "$candidate" ]] || continue
  echo "Checking AI environment: $candidate"
  if "$candidate" -c 'import sys,torch; print("Python",sys.version.split()[0],"Torch",torch.__version__,"CUDA",torch.version.cuda); assert sys.version_info[:2]==(3,12); assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8" and torch.cuda.is_available()'; then
    py="$candidate"
    break
  fi
done
[[ -n "$py" ]] || { echo "::error::未找到符合当前 cp312/Torch2.7.1/cu128 基线的 AI .venv；不创建或修改其他环境"; exit 1; }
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
export TORCH_CUDA_ARCH_LIST="$("$py" -c 'import torch; a,b=torch.cuda.get_device_capability(); print(f"{a}.{b}")')"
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
cp tests/native_smoke.py "$out/native_smoke.py"
cd "$out"
PYTHONPATH="$testdir:$deps" "$py" -P native_smoke.py
