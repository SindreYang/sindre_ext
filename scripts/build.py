"""一次构建全部已集成扩展，只输出一个 sindre_ext wheel。"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import zipfile


def main():
    """构建并验证统一 wheel 的结构，不覆盖已有产物。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or root / "wheels" / "unified"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps",
                        "--no-build-isolation", "--wheel-dir", temp, str(root)], check=True)
        wheels = list(Path(temp).glob("sindre_ext-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("必须仅产生一个 sindre_ext wheel")
        with zipfile.ZipFile(wheels[0]) as wheel:
            names = wheel.namelist()
            for name in ("pointops", "pointops2", "pointgroup_ops", "diso"):
                prefix = f"sindre_ext/{name}/_C"
                if not any(p.startswith(prefix) and p.endswith((".so", ".pyd")) for p in names):
                    raise RuntimeError(f"缺少原生模块: {name}")
            if "sindre_ext/_build_info.json" not in names:
                raise RuntimeError("缺少 ABI 构建信息")
        dest = output / wheels[0].name
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copy2(wheels[0], dest)
        print(dest)


if __name__ == "__main__":
    main()
