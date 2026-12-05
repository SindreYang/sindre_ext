"""从固定源码统一构建 sindre_ext 原生 wheel，不合并或依赖旧 wheel。"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
from packaging.version import Version
from setuptools import setup
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parent
ALL_MODULES = ("pointops", "pointops2", "pointgroup_ops", "diso")
MODULES = tuple(os.getenv("SINDRE_EXT_CORE_COMPONENTS", ",".join(ALL_MODULES)).split(","))
if not MODULES or not set(MODULES).issubset(ALL_MODULES):
    raise ValueError("核心构建组件选择无效")
PACKAGE_DIRS = {f"sindre_ext.{name}": f"library/{name}/functions" for name in MODULES if name != "diso"}
if "diso" in MODULES:
    PACKAGE_DIRS["sindre_ext.diso"] = "library/diso/diso"


def get_build_environment():
    """校验 Toolkit 与 Torch 的 CUDA 版本，要求显式目标架构。

    Returns:
        包含 Torch、CUDA 和目标 GPU 架构的构建元数据。
    """
    if not torch.version.cuda or not CUDA_HOME:
        raise RuntimeError("需要 CUDA 版 PyTorch 和 CUDA Toolkit")
    nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    match = re.search(r"release (\d+\.\d+)", version)
    if not match or match[1] != torch.version.cuda:
        raise RuntimeError("nvcc 与 Torch CUDA 版本必须一致")
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not arch:
        raise RuntimeError("请设置 TORCH_CUDA_ARCH_LIST，不猜测目标显卡")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "arch": arch}


def get_extensions():
    """创建四个独立原生模块，但统一归属一个 Python distribution。

    Returns:
        CUDAExtension 列表。
    """
    extensions = []
    for name in MODULES:
        source = ROOT / "library" / name / "src"
        sources = sorted(str(p.relative_to(ROOT)) for p in source.rglob("*")
                         if p.suffix in (".cpp", ".cu"))
        if not sources or not (ROOT / PACKAGE_DIRS[f"sindre_ext.{name}"] / "__init__.py").is_file():
            raise RuntimeError(f"缺少 {name} 源码；请 git submodule update --init --recursive")
        extensions.append(CUDAExtension(
            f"sindre_ext.{name}._C", sources,
            include_dirs=[str(source)],
            define_macros=[("WITH_CUDA", None)] if name == "diso" else [],
            extra_compile_args={"cxx": ["/O2"] if sys.platform == "win32" else ["-O3"],
                                "nvcc": ["-O2"]},
        ))
    return extensions


class NamespacedBuild(build_py):
    """只改写构建目录的导入路径，不修改第三方源码。"""

    def run(self):
        """复制 Python 包并适配内部原生模块名称。"""
        super().run()
        root = Path(self.build_lib) / "sindre_ext"
        for name in MODULES:
            if name == "diso":
                continue
            package = root / name
            for path in package.glob("*.py"):
                if path.name.startswith("test_"):
                    path.unlink()
                    continue
                text = path.read_text(encoding="utf-8")
                text = text.replace("from pointops._C import", "from ._C import")
                text = text.replace("from pointops import knn_query, ball_query, grouping",
                                    "from .query import knn_query, ball_query\nfrom .grouping import grouping")
                text = text.replace("import pointops2_cuda as pointops_cuda", "from . import _C as pointops_cuda")
                text = text.replace("import pointgroup_ops_cuda", "from . import _C as pointgroup_ops_cuda")
                if name == "pointops2" and path.name == "__init__.py":
                    text = "from .pointops import *\n"
                path.write_text(text, encoding="utf-8")
        for name in MODULES:
            init = root / name / "__init__.py"
            init.write_text("from .. import _check_abi\n_check_abi()\n" +
                            init.read_text(encoding="utf-8"), encoding="utf-8")
        (root / "_build_info.json").write_text(json.dumps(ENV, indent=2), encoding="utf-8")
        if "diso" in MODULES:
            (root / "diso" / "UPSTREAM_LICENSE.txt").write_bytes((ROOT / "library/diso/LICENSE").read_bytes())


ENV = get_build_environment()
torch_version = Version(ENV["torch"])
arch_tag = re.sub(r"[^a-z0-9]+", ".", ENV["arch"].lower()).strip(".")
version = "2.0.0.dev0+torch" + torch_version.base_version + ".cu" + ENV["cuda"].replace(".", "") + ".arch." + arch_tag
if set(MODULES) != set(ALL_MODULES):
    version += ".diagnostic." + ".".join(MODULES).replace("_", ".")
setup(
    name="sindre_ext", version=version,
    description="Unified PyTorch / CUDA native extensions",
    python_requires=">=3.10",
    install_requires=["torch==" + ENV["torch"], "numpy", "trimesh", "packaging>=23"],
    packages=["sindre_ext", *PACKAGE_DIRS],
    package_dir=PACKAGE_DIRS,
    package_data={"sindre_ext": ["manifest.json"]},
    ext_modules=get_extensions(),
    cmdclass={"build_ext": BuildExtension, "build_py": NamespacedBuild},
    zip_safe=False,
)
