import hashlib, json, os, shutil, urllib.request, zipfile
from pathlib import Path, PurePosixPath
base = "https://developer.download.nvidia.com/compute/cuda/redist/"
root = Path(os.environ["SINDRE_CUDA_ROOT"])
with urllib.request.urlopen(base + "redistrib_12.8.1.json", timeout=60) as response:
    manifest = json.load(response)
full = ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvrtc", "cuda_nvtx")
headers = ("libcublas", "libcusparse", "libcusolver", "libcurand", "libcufft", "libnvjitlink")
for name in full + headers:
    entry = manifest[name]["windows-x86_64"]
    archive = root / (name + ".zip")
    print("CUDA component:", name, entry["relative_path"], flush=True)
    with urllib.request.urlopen(base + entry["relative_path"], timeout=120) as src, archive.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != entry["sha256"] or archive.stat().st_size != int(entry["size"]):
        raise RuntimeError("CUDA archive integrity failure: " + name)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = PurePosixPath(item.filename).parts
            if item.is_dir() or len(parts) < 2:
                continue
            rel = parts[1:]
            allowed = ("include", "lib") if name == "libcublas" else (("include",) if name in headers else ("bin", "include", "lib", "nvvm"))
            if rel[0] not in allowed:
                continue
            if any(p in ("..", ".") or ":" in p or chr(92) in p for p in rel):
                raise RuntimeError("Unsafe CUDA archive entry")
            if rel[0] == "lib" and len(rel) == 2 and rel[1].endswith(".lib"):
                rel = ("lib", "x64", rel[1])
            target = root.joinpath(*rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    archive.unlink()
for rel in ("bin/nvcc.exe", "include/cuda_runtime.h", "lib/x64/cudart.lib", "lib/x64/cublas.lib", "lib/x64/cublasLt.lib"):
    if not (root / rel).is_file():
        raise RuntimeError("Missing CUDA file: " + rel)
