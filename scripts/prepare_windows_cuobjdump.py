"""下载并校验 CUDA 12.8.1 的独立 cuobjdump 工具，不安装完整 Toolkit。"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"


def download(root):
    """下载 NVIDIA 官方 redistributable 并安全提取 cuobjdump.exe。"""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE + "redistrib_12.8.1.json", timeout=60) as response:
        manifest = json.load(response)
    entry = manifest["cuda_cuobjdump"]["windows-x86_64"]
    archive = root / "cuda_cuobjdump.zip"
    print("CUDA cuobjdump:", entry["relative_path"], flush=True)
    with urllib.request.urlopen(BASE + entry["relative_path"], timeout=120) as source, archive.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"] or archive.stat().st_size != int(entry["size"]):
        raise RuntimeError("CUDA cuobjdump archive integrity failure")
    extracted = 0
    with zipfile.ZipFile(archive) as package:
        for item in package.infolist():
            parts = PurePosixPath(item.filename).parts
            if item.is_dir() or len(parts) < 2 or parts[1] != "bin":
                continue
            rel = parts[1:]
            if any(part in ("", ".", "..") or ":" in part or chr(92) in part for part in rel):
                raise RuntimeError("Unsafe cuobjdump archive entry")
            target = root.joinpath(*rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            extracted += 1
    archive.unlink()
    executable = root / "bin" / "cuobjdump.exe"
    if not executable.is_file() or extracted == 0:
        raise RuntimeError("CUDA archive does not contain bin/cuobjdump.exe")
    print("CUDA cuobjdump ready:", executable, flush=True)
    return executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    download(args.root)


if __name__ == "__main__":
    main()
