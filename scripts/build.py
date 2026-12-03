"""独立构建已检出的上游扩展，按实际环境归档 wheel。"""
import argparse
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from sindre_ext import get_environment


def main():
    """编译指定源码目录；失败时以非零状态退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = get_environment()
    if not env["torch"] or not env["cuda"]:
        raise RuntimeError("需要 CUDA 版 PyTorch")
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True)
    match = re.search(r"release (\d+\.\d+)", nvcc)
    if not match or match[1] != env["cuda"]:
        raise RuntimeError("nvcc 与 PyTorch CUDA 构建版本不一致")
    if not os.getenv("TORCH_CUDA_ARCH_LIST"):
        raise RuntimeError("请显式设置 TORCH_CUDA_ARCH_LIST")
    target_dir = root / "wheels" / env["python"] / ("torch"+env["torch"]) / ("cu"+env["cuda"].replace(".", "")) / env["platform"] / env["machine"] / "local"
    target_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in args.targets:
        source = (root / "library" / name).resolve()
        if not source.is_relative_to(root / "library") or not (source / "setup.py").is_file() and not (source / "pyproject.toml").is_file():
            failures.append(name)
            continue
        try:
            with tempfile.TemporaryDirectory() as output:
                subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", output, str(source)], check=True)
                wheels = list(Path(output).glob("*.whl"))
                if len(wheels) != 1:
                    raise RuntimeError("预期单一构建产物")
                wheel = wheels[0]
                dest = target_dir / wheel.name
                if dest.exists():
                    raise FileExistsError(dest)
                shutil.copy2(wheel, dest)
                dest.with_suffix(".build.json").write_text(json.dumps({"environment": env, "arch_list": os.environ["TORCH_CUDA_ARCH_LIST"], "nvcc": match[1], "source": name}, indent=2), encoding="utf-8")
                print(dest)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failures.append(name)
    if failures:
        raise SystemExit("构建失败: "+", ".join(failures))


if __name__ == "__main__":
    main()
