"""从上游源码逐项构建，全部通过后只发布一个统一 wheel。"""
import argparse
from email.parser import Parser
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "library/components.json").read_text(encoding="utf-8"))
COMPONENTS = PLAN["components"]


def run(args, **kwargs):
    """运行构建命令，保留原生错误日志。"""
    subprocess.run(args, check=True, **kwargs)


def get_source(component, scratch):
    """检出固定上游版本，或使用仓库内源码；不读取历史 wheel。"""
    source = component["source"]
    if source.get("recover_python"):
        from recover_runtime import recover
        return recover(scratch / "sources" / component["name"])
    if "repo" in source:
        checkout = scratch / "sources" / component["name"]
        checkout.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "init", str(checkout)])
        if sys.platform == "win32":
            run(["git", "-C", str(checkout), "config", "core.longpaths", "true"])
        run(["git", "-C", str(checkout), "remote", "add", "origin", "https://github.com/" + source["repo"] + ".git"])
        run(["git", "-C", str(checkout), "fetch", "--depth", "1", "origin", source["ref"]])
        run(["git", "-C", str(checkout), "checkout", "--detach", source["ref"]])
        if component["name"] == "xformers":
            # 仅 NVIDIA CUDA：ROCm CK 源码不参与构建，避免 Windows 长路径和无关依赖。
            run(["git", "-c", "core.longpaths=true", "-C", str(checkout), "submodule", "update", "--init",
                 "third_party/cutlass", "third_party/flash-attention"])
            run(["git", "-c", "core.longpaths=true", "-C", str(checkout / "third_party/flash-attention"),
                 "submodule", "update", "--init", "csrc/cutlass"])
        else:
            run(["git", "-c", "core.longpaths=true", "-C", str(checkout), "submodule", "update", "--init", "--recursive"])
        path = checkout / source["path"]
    else:
        path = ROOT / source["path"]
    if not path.is_dir():
        raise RuntimeError(component.get("blocker", f"缺少源码: {path}"))
    return path


def configure_pytorch3d_cuda(env):
    """拒绝 CPU-only PyTorch3D 构建，不要求编译机器具有 GPU。"""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    target = PLAN["release_targets"]
    if torch.version.cuda != target["cuda"] or not CUDA_HOME:
        raise RuntimeError("PyTorch3D 需要目标 CUDA Torch 和完整 Toolkit")
    nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
    if not nvcc.is_file():
        raise RuntimeError("PyTorch3D CUDA 编译器不存在")
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    if f"release {target['cuda']}," not in version:
        raise RuntimeError("PyTorch3D Toolkit 版本与发行目标不一致")
    if not env.get("TORCH_CUDA_ARCH_LIST"):
        raise RuntimeError("PyTorch3D 缺少显式 CUDA 架构")
    env["FORCE_CUDA"] = "1"
    env.pop("PYTORCH3D_NO_EXTENSION", None)
    env.pop("PYTORCH3D_FORCE_NO_CUDA", None)
    print("PyTorch3D CUDA build:", torch.__version__, CUDA_HOME,
          env["TORCH_CUDA_ARCH_LIST"], flush=True)


def check_pytorch3d_wheel(wheel):
    """拒绝未包含可加载原生扩展的 PyTorch3D wheel。"""
    from importlib.machinery import EXTENSION_SUFFIXES
    expected = {"pytorch3d/_C" + suffix for suffix in EXTENSION_SUFFIXES}
    with zipfile.ZipFile(wheel) as archive:
        matches = [item for item in archive.infolist() if item.filename in expected]
        if len(matches) != 1 or matches[0].file_size == 0:
            raise RuntimeError("PyTorch3D wheel 缺少唯一非空原生 _C 扩展")


def build_component(component, scratch, dependency_path):
    """调用上游构建系统，临时产物仅用于同一次统一打包。"""
    name = component["name"]
    src = get_source(component, scratch)
    output = scratch / "intermediate" / name
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(component.get("env", {}))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(dependency_path), env.get("PYTHONPATH")]))
    if name == "pytorch3d":
        configure_pytorch3d_cuda(env)
    if name == "torch_spline_conv":
        # CUDA 内核以连续指针访问张量；sum().backward() 常产生 stride=0 的梯度视图。
        # 在 C++ 公共入口规范布局，连续张量不复制，避免 Python 包装遗漏 torch.ops 调用。
        patches = {
            "csrc/weighting.cpp": (
                ("auto grad_out = grad_outs[0];", "auto grad_out = grad_outs[0].contiguous();"),
                ("  weight = weight.contiguous();\n  return SplineWeighting::apply",
                 "  weight = weight.contiguous();\n  basis = basis.contiguous();\n"
                 "  weight_index = weight_index.contiguous();\n  return SplineWeighting::apply"),
            ),
            "csrc/basis.cpp": (
                ("auto grad_basis = grad_outs[0];", "auto grad_basis = grad_outs[0].contiguous();"),
                ("  pseudo = pseudo.contiguous();\n  auto result = SplineBasis::apply",
                 "  pseudo = pseudo.contiguous();\n  kernel_size = kernel_size.contiguous();\n"
                 "  is_open_spline = is_open_spline.contiguous();\n  auto result = SplineBasis::apply"),
            ),
        }
        for relative, replacements in patches.items():
            source_path = src / relative
            source = source_path.read_text(encoding="utf-8")
            for old, new in replacements:
                if source.count(old) != 1:
                    raise RuntimeError(f"torch_spline_conv source changed: {relative}")
                source = source.replace(old, new, 1)
            source_path.write_text(source, encoding="utf-8")
    if name == "xformers":
        # 固定版本 xformers 与新版独立 FlashAttention 的二进制接口不同。
        # 优先使用上游已检查 schema 的 PyTorch 内置后端；不放宽外部版本门槛。
        flash = src / "xformers/ops/fmha/flash.py"
        source = flash.read_text(encoding="utf-8")
        old = "elif importlib.util.find_spec(\"flash_attn\"):\n    import flash_attn\n    import flash_attn.flash_attn_interface\n\n    if hasattr(flash_attn.flash_attn_interface, \"flash_attn_cuda\"):\n        _C_flashattention = flash_attn.flash_attn_interface.flash_attn_cuda\n    else:\n        _C_flashattention = flash_attn.flash_attn_interface.flash_attn_gpu\n\n    FLASH_VERSION = flash_attn.__version__\n    FLASH_VER_MIN = (2, 7, 1)\n    FLASH_VER_LAST = (2, 8, 0)  # last supported, inclusive\n    flash_ver_parsed = tuple(int(s) for s in FLASH_VERSION.split(\".\")[:3])\n    if (\n        flash_ver_parsed < FLASH_VER_MIN or flash_ver_parsed > FLASH_VER_LAST\n    ) and os.environ.get(\"XFORMERS_IGNORE_FLASH_VERSION_CHECK\", \"0\") != \"1\":\n        raise ImportError(\n            f\"Requires Flash-Attention version >={'.'.join([str(i) for i in FLASH_VER_MIN])},\"\n            f\"<={'.'.join([str(i) for i in FLASH_VER_LAST])} \"\n            f\"but got {FLASH_VERSION}.\"\n        )\n    VARLEN_LSE_PACKED = True\n\nelif _TRY_PT_FLASH_ATTN:\n    pt_flash_is_old = is_pt_flash_old(force=True) is True\n    FLASH_VERSION = torch.nn.attention._get_flash_version()  # type: ignore\n    VARLEN_LSE_PACKED = not pt_flash_is_old\n    _USE_PT_FLASH_ATTN = True"
        new = "elif _TRY_PT_FLASH_ATTN and is_pt_flash_old(force=False) is not None:\n    # Prefer the schema-checked PyTorch backend over an external, newer ABI.\n    pt_flash_is_old = is_pt_flash_old(force=True) is True\n    FLASH_VERSION = torch.nn.attention._get_flash_version()\n    VARLEN_LSE_PACKED = not pt_flash_is_old\n    _USE_PT_FLASH_ATTN = True\n\nelif importlib.util.find_spec(\"flash_attn\"):\n    import flash_attn\n    from packaging.version import Version\n\n    # Never call an unvalidated external binary API. Other xFormers backends\n    # remain usable when the external FlashAttention version is incompatible.\n    external_version = Version(flash_attn.__version__)\n    if Version(\"2.7.1\") <= external_version <= Version(\"2.8.0\"):\n        import flash_attn.flash_attn_interface\n        if hasattr(flash_attn.flash_attn_interface, \"flash_attn_cuda\"):\n            _C_flashattention = flash_attn.flash_attn_interface.flash_attn_cuda\n        else:\n            _C_flashattention = flash_attn.flash_attn_interface.flash_attn_gpu\n        FLASH_VERSION = flash_attn.__version__\n        VARLEN_LSE_PACKED = True"
        if source.count(old) != 1:
            raise RuntimeError("xformers FlashAttention backend selection changed")
        flash.write_text(source.replace(old, new, 1), encoding="utf-8")
    if name == "flash_attn" and sys.platform == "win32":
        # 从只初始化 CUTLASS 的源码构建，不借用原 submodule 工作树或触发 CK 检出。
        copied = scratch / "fa"
        shutil.copytree(src, copied, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info", "__pycache__", "composable_kernel"))
        src = copied
        if not (src / "csrc/cutlass/include/cutlass/cutlass.h").is_file():
            raise RuntimeError("FlashAttention CUDA CUTLASS headers missing")
    if name == "pytorch3d" and sys.platform == "win32":
        # 不直接修改 git submodule；复制到短路径的临时工作区后再适配 MSVC。
        copied = scratch / "p3d"
        shutil.copytree(src, copied, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info", "__pycache__"))
        src = copied
        setup = src / "setup.py"
        text = setup.read_text(encoding="utf-8")
        old = 'extra_compile_args = {"cxx": ["-std=c++17"]}'
        if old not in text:
            raise RuntimeError("PyTorch3D MSVC 编译参数已变化")
        setup.write_text(text.replace(old, 'extra_compile_args = {"cxx": ["/std:c++17"]}', 1), encoding="utf-8")
    if name == "pyg_lib" and sys.platform == "win32":
        # Torch 2.7.1 的 CMake 默认在源码目录找 NVTX3；指定 Toolkit 内的正式头文件，
        # 避免错误回退到 CUDA 12.8 已不再提供的旧 nvToolsExt 链接目标。
        from torch.utils.cpp_extension import CUDA_HOME
        nvtx = Path(CUDA_HOME) / "include" if CUDA_HOME else None
        if not nvtx or not (nvtx / "nvtx3" / "nvToolsExt.h").is_file():
            raise RuntimeError("CUDA Toolkit 缺少 NVTX3 头文件")
        cmake = src / "CMakeLists.txt"
        text = cmake.read_text(encoding="utf-8")
        old = "find_package(Torch REQUIRED)"
        if text.count(old) != 1:
            raise RuntimeError("pyg_lib Torch CMake 入口已变化")
        cmake.write_text(text.replace(old, 'set(nvtx3_dir "' + nvtx.as_posix() +
                         '" CACHE PATH "CUDA NVTX3 headers" FORCE)\n' + old, 1), encoding="utf-8")
    if name == "o_voxel":
        # GCC 接受非标准 double 字面量 d 后缀，MSVC 拒绝；标准浮点字面量默认就是 double。
        grid = src / "src/convert/flexible_dual_grid.cpp"
        source = grid.read_text(encoding="utf-8")
        for old, new in (("segment_length < 1e-6d", "segment_length < 1e-6"),
                         ("dir[axis] == 0.0d", "dir[axis] == 0.0")):
            if source.count(old) != 1:
                raise RuntimeError(f"o_voxel literal source changed: {old}")
            source = source.replace(old, new, 1)
        grid.write_text(source, encoding="utf-8")
    if name == "flex_gemm" and sys.platform == "win32":
        # 泛型 lambda 中 auto 的初始化依赖模板参数，MSVC/NVCC 无法稳定解析 data_ptr<T>。
        # 显式 Tensor 类型消除依赖名歧义，不修改算法、数据类型或 CUDA kernel。
        source = src / "flex_gemm/kernels/cuda/spconv/sparse_neighbor_map.cu"
        text = source.read_text(encoding="utf-8")
        for old, new in (("auto expanded_keys = torch::empty(", "torch::Tensor expanded_keys = torch::empty("),
                         ("auto valid_keys = std::get<0>(unique_results);", "torch::Tensor valid_keys = std::get<0>(unique_results);")):
            if old not in text:
                raise RuntimeError("FlexGEMM 泛型 lambda 源码已变化")
            text = text.replace(old, new)
        source.write_text(text, encoding="utf-8")
    if name == "diff_gaussian_rasterization":
        header = src / "cuda_rasterizer" / "rasterizer_impl.h"
        original = header.read_text(encoding="utf-8")
        anchor = "#include <iostream>\n#include <vector>\n"
        if "#include <cstdint>" not in original or "#include <stdint.h>" not in original:
            if anchor not in original:
                raise RuntimeError("diff Gaussian rasterizer header changed; recheck integer type includes")
            header.write_text(original.replace(anchor, anchor + "#include <cstdint>\n#include <stdint.h>\n", 1), encoding="utf-8")
    if name == "pointnet2_ops":
        setup_file = src / "setup.py"
        text = setup_file.read_text(encoding="utf-8")
        old = 'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"'
        if old not in text:
            raise RuntimeError("PointNet2 上游架构配置已改变，请复核补丁")
        setup_file.write_text(text.replace(old, 'assert os.environ.get("TORCH_CUDA_ARCH_LIST")'), encoding="utf-8")
    if name == "nvdiffrec" and sys.platform.startswith("linux"):
        from torch.utils.cpp_extension import CUDA_HOME
        if CUDA_HOME:
            stubs = Path(CUDA_HOME) / "lib64/stubs"
            if not stubs.is_dir():
                stubs = Path(CUDA_HOME) / "targets/x86_64-linux/lib/stubs"
            if stubs.is_dir():
                # 仅构建时链接 driver stub，绝不放入运行时 LD_LIBRARY_PATH 或 wheel。
                env["LIBRARY_PATH"] = os.pathsep.join(filter(None, [env.get("LIBRARY_PATH"), str(stubs)]))
    if name in ("spconv", "cumm"):
        import torch
        env["CUMM_CUDA_VERSION"] = torch.version.cuda
        env["CUMM_CUDA_ARCH_LIST"] = env["TORCH_CUDA_ARCH_LIST"]
        # pip 后端可能优先导入调用者已有的 cumm/spconv；固定当前源码与临时依赖。
        env["PYTHONPATH"] = os.pathsep.join([str(src), env["PYTHONPATH"]])
        setup = src / "setup.py"
        source = setup.read_text(encoding="utf-8")
        anchor = "sys.path.append(str(Path(__file__).parent))"
        if anchor not in source:
            raise RuntimeError(f"{name}: 上游源码导入入口已变化")
        setup.write_text(source.replace(anchor, "sys.path.insert(0, str(Path(__file__).resolve().parent))", 1), encoding="utf-8")
        if name == "cumm":
            # PCCM 部分生成的 CUDA 编译单元未继承公共架构参数，实测落入 nvcc 默认 SM52。
            # 用 nvcc 自身的进程级参数覆盖本组件所有编译单元（不改变其他组件的环境）。
            arch_flags = []
            for arch in env["CUMM_CUDA_ARCH_LIST"].replace(" ", ";").split(";"):
                if not arch:
                    continue
                number = arch.removesuffix("+PTX").replace(".", "")
                if not number.isdigit():
                    raise RuntimeError(f"cumm: unsupported CUDA architecture {arch}")
                arch_flags.append(f"-gencode=arch=compute_{number},code=sm_{number}")
                if arch.endswith("+PTX"):
                    arch_flags.append(f"-gencode=arch=compute_{number},code=compute_{number}")
            if not arch_flags:
                raise RuntimeError("cumm: CUDA architecture list is empty")
            env["NVCC_PREPEND_FLAGS"] = " ".join(filter(None, [env.get("NVCC_PREPEND_FLAGS"), *arch_flags]))
            print("cumm explicit nvcc architectures:", " ".join(arch_flags), flush=True)
            # 旧 cumm 的 arch 白名单早于 Blackwell；允许 12.0，但不宣称旧 GEMM 内核已兼容。
            common = src / "cumm/common.py"
            common_text = common.read_text(encoding="utf-8")
            anchor = "'8.6', '8.9', '9.0'"
            if anchor not in common_text:
                raise RuntimeError("cumm 架构白名单已变化，请复核 SM120 适配")
            common.write_text(common_text.replace(anchor, "'8.6', '8.9', '9.0', '12.0'", 1), encoding="utf-8")
            headers = src / "include"
            constants = src / "cumm/constants.py"
            source = constants.read_text(encoding="utf-8")
            start = source.index("TENSORVIEW_INCLUDE_PATH = _TENSORVIEW_INCLUDE_PATHS[0]")
            end = source.index("TENSORVIEW_LIBCUDACXX_PATH =", start)
            source = source[:start] + (
                'TENSORVIEW_INCLUDE_PATH = next((str(p) for p in (PACKAGE_ROOT / "include", PACKAGE_ROOT.parent / "include") '
                'if (p / "tensorview/core/all.h").is_file()), "")\n'
                'TENSORVIEW_INCLUDE_PATH = os.getenv("CUMM_INCLUDE_PATH", TENSORVIEW_INCLUDE_PATH)\n'
                'if not TENSORVIEW_INCLUDE_PATH or not (Path(TENSORVIEW_INCLUDE_PATH) / "tensorview/core/all.h").is_file():\n'
                '    raise RuntimeError("TensorView headers not found")\n'
            ) + source[end:]
            constants.write_text(source, encoding="utf-8")
        else:
            headers = dependency_path / "cumm/include"
            if not (dependency_path / "cumm/__init__.py").is_file():
                raise RuntimeError("spconv 缺少本轮构建的 cumm 包")
        if not (headers / "tensorview/core/all.h").is_file() or not (headers / "tensorview/pybind_utils.h").is_file():
            raise RuntimeError(f"{name}: 缺少指定 TensorView 头文件: {headers}")
        env["CUMM_INCLUDE_PATH"] = str(headers)
        print(f"{name}: TensorView headers = {headers}", flush=True)
        if name == "spconv":
            run([sys.executable, "-c",
                 "from pathlib import Path; import cumm,sys; from packaging.version import Version; "
                 "assert Path(cumm.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), cumm.__file__; "
                 "assert Version('0.7.11') <= Version(cumm.__version__) < Version('0.8.0'), cumm.__version__; "
                 "print('Verified build dependency:', cumm.__file__, cumm.__version__)",
                 str(dependency_path)], env=env, cwd=src)

    if component.get("adapter") == "bitsandbytes":
        import torch
        cuda = torch.version.cuda
        if not cuda or not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            raise RuntimeError("bitsandbytes 需要 CUDA Torch 与显式架构")
        arch = os.environ["TORCH_CUDA_ARCH_LIST"].replace(" ", ";").split(";")
        capabilities = [a.replace("+PTX", "").replace(".", "") for a in arch if a]
        if not capabilities or not all(a.isdigit() for a in capabilities):
            raise RuntimeError("bitsandbytes 需要数字 CUDA 架构")
        for backend in ("cpu", "cuda"):
            build = scratch / ("bitsandbytes-" + backend)
            cmd = ["cmake", "-S", str(src), "-B", str(build), "-DCOMPUTE_BACKEND="+backend,
                   "-DCMAKE_BUILD_TYPE=Release"]
            if backend == "cuda":
                cmd += ["-DCUDA_VERSION="+cuda.replace(".", ""), "-DCOMPUTE_CAPABILITY="+";".join(capabilities)]
            run(cmd, env=env)
            run(["cmake", "--build", str(build), "--config", "Release"], env=env)
        package = src / "bitsandbytes"
        for suffix in ("cpu", "cuda"+cuda.replace(".", "")):
            if not any(p.suffix in (".so", ".dll") for p in package.glob("libbitsandbytes_"+suffix+".*")):
                raise RuntimeError("缺少 bitsandbytes 动态库: "+suffix)
    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "--no-cache-dir", "--no-binary", ":all:", "--wheel-dir", str(output), str(src)], env=env)
    wheels = list(output.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"{name}: 预期单一临时构建产物")
    if name == "pytorch3d":
        check_pytorch3d_wheel(wheels[0])
    if name == "bitsandbytes":
        with zipfile.ZipFile(wheels[0]) as archive:
            for suffix in ("cpu", "cuda"+cuda.replace(".", "")):
                if not any(Path(p).stem == "libbitsandbytes_"+suffix and Path(p).suffix in (".so", ".dll") for p in archive.namelist()):
                    raise RuntimeError("bitsandbytes wheel 缺少动态库: "+suffix)
    if name in ("cumm", "spconv"):
        # 上游默认 setup.py 可生成纯 Python/JIT wheel；完整构建必须包含 AOT 扩展。
        with zipfile.ZipFile(wheels[0]) as archive:
            if not any(p.startswith(name + "/core_cc") and p.endswith((".so", ".pyd")) for p in archive.namelist()):
                raise RuntimeError(f"{name}: wheel 缺少预编译 core_cc 原生模块")
            if name == "cumm":
                for header in ("tensorview/core/all.h", "tensorview/pybind_utils.h"):
                    if "cumm/include/" + header not in archive.namelist():
                        raise RuntimeError(f"cumm wheel 缺少运行时头文件: {header}")
    # 诊断构建也验证真实模块根与平台标签，避免空壳 wheel 被记为成功。
    with tempfile.TemporaryDirectory(dir=scratch) as audit:
        metadata = unpack_wheel(wheels[0], Path(audit), component)
        module = component["module"].split(".")[0]
        if not any(p == module or p.startswith(module + ".") for p in metadata["roots"]):
            raise RuntimeError(f"wheel 缺少预期模块: {module}")
    return wheels[0]


def unpack_wheel(wheel, target, component=None):
    """安全解包，保留模块原名并拒绝不同文件相互覆盖。

    Returns:
        上游 distribution 名称、依赖与原生模块根路径。
    """
    if not set(sys_tags()).intersection(parse_wheel_filename(wheel.name)[3]):
        raise RuntimeError(f"wheel 平台或 Python ABI 不匹配: {wheel.name}")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise RuntimeError(f"wheel 元数据异常: {wheel.name}")
        info_dir = metadata[0].split("/")[0]
        info = Parser().parsestr(archive.read(metadata[0]).decode("utf-8"))
        roots = set()
        files = set()
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if item.is_dir():
                continue
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename or ":" in item.filename:
                raise RuntimeError("非法 wheel 路径")
            parts = path.parts
            if component and parts[0] == info_dir:
                if parts[-1] == "RECORD":
                    continue
                parts = ("sindre_ext", "_upstream_metadata", component["name"], *parts[1:])
            elif component and parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
                    raise RuntimeError(f"未适配 wheel data 安装路径: {item.filename}")
                parts = parts[2:]
                roots.add(parts[0])
            elif component:
                roots.add(parts[0])
            if component and parts[0] != "sindre_ext":
                files.add(PurePosixPath(*parts).as_posix())
            dest = target.joinpath(*parts)
            # 流式解包大二进制，避免 Open3D / FlashAttention 单文件占用大量内存。
            import hashlib
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                def digest(stream):
                    result = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        result.update(chunk)
                    return result.digest()
                with dest.open("rb") as left, archive.open(item) as right:
                    if digest(left) != digest(right):
                        raise RuntimeError(f"上游文件冲突: {dest.relative_to(target)}")
            else:
                with archive.open(item) as source, dest.open("xb") as out:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
        return {"distribution": info["Name"], "version": info["Version"],
                "requires": info.get_all("Requires-Dist", []), "roots": sorted(roots),
                "files": sorted(files)}


def adapt_bundled_windows_versions(target, records):
    """使用实际上游 wheel 版本，避免依赖不存在的独立 dist-info。"""
    if sys.platform != "win32" or "nvdiffrast" not in records:
        return
    record = records["nvdiffrast"]
    if canonicalize_name(record["distribution"]) != "nvdiffrast":
        raise RuntimeError("nvdiffrast wheel distribution mismatch")
    version = record["version"]
    Version(version)
    init = target / "nvdiffrast" / "__init__.py"
    source = init.read_text(encoding="utf-8")
    expected = (
        "from importlib.metadata import version\n\n"
        "__version__ = version(__package__ or 'nvdiffrast')\n"
    )
    if source.count(expected) != 1:
        raise RuntimeError("nvdiffrast version source changed; recheck bundled version lookup")
    init.write_text(source.replace(expected, f"__version__ = {version!r}\n", 1), encoding="utf-8")


def adapt_windows_flex_gemm(target):
    """让 Windows 无驱动环境能导入，保留真实 GPU 的原调优路径。"""
    package = target / "flex_gemm"
    init = package / "__init__.py"
    kernels = package / "kernels" / "__init__.py"
    root_source = init.read_text(encoding="utf-8")
    kernel_source = kernels.read_text(encoding="utf-8")
    root_anchor = (
        "from . import kernels\nfrom . import ops\nfrom . import utils\n\n\n"
        "if USE_AUTOTUNE_CACHE:\n    utils.load_autotune_cache()\n"
    )
    kernel_anchor = "from . import triton\nfrom . import cuda\n"
    if root_source.count(root_anchor) != 1 or kernel_source != kernel_anchor:
        raise RuntimeError("FlexGEMM import source changed; recheck CUDA initialization")
    root_patch = (
        "import torch\n\n"
        "_GPU_AVAILABLE = torch.cuda.is_available()\n"
        "from . import kernels\nfrom . import ops\nfrom . import utils\n\n\n"
        "if USE_AUTOTUNE_CACHE and _GPU_AVAILABLE:\n    utils.load_autotune_cache()\n"
    )
    kernel_patch = (
        "from importlib import import_module\n"
        "from .. import _GPU_AVAILABLE\n\n"
        "if _GPU_AVAILABLE:\n    from . import triton\n"
        "from . import cuda\n\n"
        "def __getattr__(name):\n"
        "    if name == 'triton':\n"
        "        return import_module('.triton', __name__)\n"
        "    raise AttributeError(name)\n"
    )
    init.write_text(root_source.replace(root_anchor, root_patch, 1), encoding="utf-8")
    kernels.write_text(kernel_patch, encoding="utf-8")


def pack_all(core, built, target, output, scratch):
    """将源码构建的中间产物重新打包为单个 distribution 并重建 RECORD。"""
    unpack_wheel(core, target)
    records = {}
    for component, wheel in built:
        records[component["name"]] = unpack_wheel(wheel, target, component)
        module = component["module"].split(".")[0]
        if not any(p == module or p.startswith(module + ".") for p in records[component["name"]]["roots"]):
            raise RuntimeError(f"缺少预期导入模块: {component['name']} -> {module}")
    adapt_bundled_windows_versions(target, records)
    if sys.platform == "win32" and "flex_gemm" in records:
        adapt_windows_flex_gemm(target)
    # simple_knn 上游只有 namespace 包；将统一 wheel 中的包变为普通包，
    # 防止 Python 将用户环境中同名 namespace 路径合并进来。
    if "simple_knn" in records:
        package = target / "simple_knn"
        record = records["simple_knn"]
        if not any(p.startswith("simple_knn/_C.") and p.endswith((".so", ".pyd")) for p in record["files"]):
            raise RuntimeError("simple_knn 缺少原生 _C 模块")
        init = package / "__init__.py"
        if not init.exists():
            init.write_text('"""Bundled simple_knn native package."""\n', encoding="utf-8")
            record["files"].append("simple_knn/__init__.py")
            record["files"].sort()
    info_dir = next(target.glob("sindre_ext-*.dist-info"))
    meta = info_dir / "METADATA"
    info = Parser().parsestr(meta.read_text(encoding="utf-8"))
    # 校验内部依赖，不把不兼容的版本约束直接丢弃。
    bundled = {canonicalize_name(x["distribution"]): x["version"] for x in records.values()}
    for name in ("cumm", "spconv"):
        if name in records:
            bundled[canonicalize_name(name)] = records[name]["version"]
    components = {component["name"]: component for component, _ in built}
    providers = {canonicalize_name(record["distribution"]): name for name, record in records.items()}
    for name in ("cumm", "spconv"):
        if name in records:
            providers[canonicalize_name(name)] = name
    existing = info.get_all("Requires-Dist", [])
    for name, record in records.items():
        component = components[name]
        for req in dict.fromkeys(record["requires"] + component.get("runtime_requires", [])):
            parsed = Requirement(req)
            if parsed.marker and "extra" in str(parsed.marker):
                continue
            key = canonicalize_name(parsed.name)
            if key in bundled:
                if parsed.marker and not parsed.marker.evaluate():
                    continue
                if parsed.url:
                    # 仅接受明确声明的内部依赖，且 URL 必须匹配已固定的上游仓库。
                    provider = providers[key]
                    source = components[provider]["source"]
                    upstream = source.get("repo")
                    ref = source.get("ref", "")
                    base_url = "git+https://github.com/" + upstream if upstream else ""
                    allowed = {base_url, base_url + ".git", base_url + "@" + ref,
                               base_url + ".git@" + ref} if base_url and len(ref) == 40 else set()
                    if provider not in component.get("requires", []) or parsed.url not in allowed:
                        raise RuntimeError(f"{name}: 未批准的内部 Git 依赖 {req}")
                    continue
                if not parsed.specifier.contains(bundled[key], prereleases=True):
                    raise RuntimeError(f"{record['distribution']}: 内部依赖 {req} 与已打包版本 {bundled[key]} 不兼容")
                continue
            if req not in existing:
                info["Requires-Dist"] = req
                existing.append(req)
    meta.write_text(info.as_string(), encoding="utf-8")
    (target / "sindre_ext" / "_bundled.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (info_dir / "RECORD").unlink(missing_ok=True)
    pack = scratch / "final"
    pack.mkdir()
    run([sys.executable, "-m", "wheel", "pack", str(target), "-d", str(pack)])
    wheels = list(pack.glob("sindre_ext-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("完整构建必须只产生一个 sindre_ext wheel")
    dest = output / wheels[0].name
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copy2(wheels[0], dest)
    print(dest)



def stage_identity():
    """同一提交、Python ABI、Torch/CUDA 和架构的分组产物才允许合并。"""
    import platform
    import torch
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "platform": sys.platform, "machine": platform.machine(),
            "python": list(sys.version_info[:2]), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "arch": os.environ["TORCH_CUDA_ARCH_LIST"]}


def wheel_digest(path):
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retain_stage(directory, core, built, identity):
    """保存内部诊断产物和完整性清单；不是独立可发布组件包。"""
    directory.mkdir()
    entries = {}
    wheels = ([("_core", core)] if core else []) + [(c["name"], w) for c, w in built]
    for name, wheel in wheels:
        target = directory / name / wheel.name
        target.parent.mkdir()
        shutil.copy2(wheel, target)
        entries[name] = {"filename": wheel.name, "sha256": wheel_digest(target)}
    (directory / "manifest.json").write_text(json.dumps({"identity": identity, "wheels": entries}, indent=2),
                                             encoding="utf-8")


def load_stages(directory, identity, expected):
    """拒绝跨提交、跨 ABI、缺失、重复或损坏的中间产物。"""
    found = {}
    for manifest in sorted(directory.glob("*/manifest.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data["identity"] != identity:
            raise RuntimeError(f"分组产物环境或提交不一致: {manifest}")
        for name, entry in data["wheels"].items():
            filename = entry["filename"]
            if name not in expected or name in found or Path(filename).name != filename or not filename.endswith(".whl"):
                raise RuntimeError(f"非法或重复分组组件: {name}")
            wheel = manifest.parent / name / filename
            if not wheel.is_file() or wheel_digest(wheel) != entry["sha256"]:
                raise RuntimeError(f"分组 wheel SHA256 不一致: {name}")
            found[name] = wheel
    if set(found) != set(expected):
        raise RuntimeError(f"分组组件不齐全: {sorted(set(expected) - set(found))}")
    return found


def main():
    """全量构建并汇总失败；单模块诊断绝不输出正式 wheel。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "wheels" / "unified")
    parser.add_argument("--component", action="append", choices=[x["name"] for x in COMPONENTS])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--scratch-dir", type=Path, help="临时构建根目录；Windows 推荐短绝对路径")
    parser.add_argument("--cache-dir", type=Path, help="当前构建提交与环境隔离的本地中间产物缓存")
    parser.add_argument("--retain-core-diagnostic", action="store_true", help="仅将四核心诊断 wheel 保存到独立目录供跨机导入测试")
    parser.add_argument("--retain-stage", action="store_true", help="仅 CI 分组暂存中间 wheel 和校验清单")
    parser.add_argument("--assemble-from", type=Path, help="同一构建的所有分组产物目录；仅生成统一 wheel")
    args = parser.parse_args()
    if args.list:
        for component in COMPONENTS:
            print(component["name"], component["source"])
        return
    if args.retain_core_diagnostic and set(args.component or []) != {"pointops", "pointops2", "pointgroup_ops", "diso"}:
        parser.error("--retain-core-diagnostic requires exactly the four core components")
    if args.retain_stage and (not args.component or args.assemble_from):
        parser.error("--retain-stage requires component selection")
    if args.assemble_from and (args.component or args.cache_dir or args.retain_core_diagnostic):
        parser.error("--assemble-from cannot build selected components")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", PLAN["release_targets"]["architectures"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.assemble_from:
        externals = [c for c in COMPONENTS if not c["source"].get("core")]
        found = load_stages(args.assemble_from, stage_identity(),
                            {"_core", *(c["name"] for c in externals)})
        scratch_root = args.scratch_dir.resolve() if args.scratch_dir else output
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="b-", dir=scratch_root) as tmp:
            scratch = Path(tmp)
            pack_all(found["_core"], [(c, found[c["name"]]) for c in externals],
                     scratch / "package", output, scratch)
        (output / "pack-report.json").write_text(json.dumps({"status": "built", "wheel": next(output.glob("sindre_ext-*.whl")).name}, indent=2), encoding="utf-8")
        return
    chosen = set(args.component or [c["name"] for c in COMPONENTS])
    while True:
        previous = set(chosen)
        for component in COMPONENTS:
            if component["name"] in chosen:
                chosen.update(component.get("requires", []))
        if chosen == previous:
            break
    report = {}
    cache = None
    if args.cache_dir:
        import hashlib
        import platform
        import torch
        import sysconfig
        from importlib.metadata import distributions
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
        if dirty.strip():
            raise RuntimeError("使用缓存必须从干净 Git checkout 构建")
        packages = sorted((dist.metadata["Name"], dist.version) for dist in distributions() if dist.metadata["Name"])
        fingerprint = {"python": sys.version, "platform": platform.platform(),
                       "torch": str(torch.__version__), "cuda": torch.version.cuda,
                       "abi": torch.compiled_with_cxx11_abi(), "soabi": sysconfig.get_config_var("SOABI"),
                       "arch": os.environ.get("TORCH_CUDA_ARCH_LIST"), "packages": packages,
                       "build_env": {k: os.environ.get(k) for k in ("CC", "CXX", "CUDA_HOME", "CFLAGS", "CXXFLAGS", "LDFLAGS", "NVCC_FLAGS")},
                       "nvcc": subprocess.check_output([str(Path(os.environ["CUDA_HOME"])/"bin/nvcc"), "--version"], text=True)}
        key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        cache = args.cache_dir.resolve() / key
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "environment.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")

    def save_report():
        """每个组件结束后持久化实际进度。"""
        temp = output / "build-report.json.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(output / "build-report.json")

    def tree_digest(paths):
        """对本地源码树生成稳定摘要，供跨提交复用未变化的组件 wheel。"""
        import hashlib
        digest = hashlib.sha256()
        for root in paths:
            root = Path(root)
            if not root.exists():
                continue
            files = [root] if root.is_file() else sorted(p for p in root.rglob("*")
                     if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts)
            for path in files:
                rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
                digest.update(rel.encode("utf-8") + b"\\0")
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
        return digest.hexdigest()

    def component_identity(component):
        source = component["source"]
        identity = {"component": component, "build_cache_key": component.get("build_cache_key", "v1")}
        if source.get("path") and not source.get("repo") and not source.get("recover_python"):
            local_source = ROOT / source["path"]
            identity["local_source_sha256"] = tree_digest([local_source])
        if source.get("recover_python"):
            identity["manifest_sha256"] = tree_digest([ROOT / "sindre_ext" / "manifest.json"])
        if component.get("requires"):
            dependencies = {c["name"]: c for c in COMPONENTS}
            identity["dependencies"] = [component_identity(dependencies[name]) for name in component["requires"]]
        return identity

    def cached(name, builder, identity):
        """按 ABI 环境与组件源码/适配版本缓存，并校验 wheel SHA256。"""
        if cache is None:
            return builder()
        import hashlib
        def sha(path):
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                return digest.hexdigest()
        identity_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = cache / name / identity_key
        folder.mkdir(parents=True, exist_ok=True)
        candidates = list(folder.glob("*.whl"))
        checksum = folder / "sha256.txt"
        if len(candidates) == 1 and checksum.is_file() and sha(candidates[0]) == checksum.read_text().strip():
            print("Reusing verified wheel cache:", name, candidates[0], flush=True)
            return candidates[0]
        wheel = builder()
        for path in candidates:
            path.unlink()
        dest = folder / wheel.name
        tmp = folder / (wheel.name + ".tmp")
        shutil.copy2(wheel, tmp)
        tmp.replace(dest)
        checksum.write_text(sha(dest), encoding="utf-8")
        return dest

    scratch_root = args.scratch_dir.resolve() if args.scratch_dir else output
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="b-", dir=scratch_root) as temp:
        scratch = Path(temp)
        dependency_path = scratch / "build-dependencies"
        dependency_path.mkdir()
        built = []
        core = None
        core_names = [c["name"] for c in COMPONENTS if c["source"].get("core")]
        selected_core = [name for name in core_names if name in chosen]
        if selected_core:
            try:
                core_output = scratch / "core"
                core_output.mkdir()
                core_env = os.environ.copy()
                core_env["SINDRE_EXT_CORE_COMPONENTS"] = ",".join(selected_core)
                def build_core():
                    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                         "--no-cache-dir", "--wheel-dir", str(core_output), str(ROOT)], env=core_env)
                    wheels = list(core_output.glob("sindre_ext-*.whl"))
                    if len(wheels) != 1:
                        raise RuntimeError("核心 wheel 数量错误")
                    return wheels[0]
                core_paths = [ROOT / "setup.py", ROOT / "pyproject.toml", ROOT / "sindre_ext",
                              ROOT / "library" / "pointops", ROOT / "library" / "pointops2",
                              ROOT / "library" / "pointgroup_ops", ROOT / "library" / "diso"]
                core_identity = {"selected_core": selected_core, "source_sha256": tree_digest(core_paths)}
                core = cached("core-"+"-".join(selected_core), build_core, core_identity)
                with zipfile.ZipFile(core) as z:
                    for name in selected_core:
                        if not any(p.startswith(f"sindre_ext/{name}/_C") and p.endswith((".so", ".pyd")) for p in z.namelist()):
                            raise RuntimeError(f"缺少核心原生模块: {name}")
                report.update({name: {"status": "built"} for name in selected_core})
            except Exception as exc:
                report.update({name: {"status": "failed", "error": str(exc)} for name in selected_core})
        save_report()
        for component in COMPONENTS:
            name = component["name"]
            if name not in chosen or component["source"].get("core"):
                continue
            try:
                if any(report.get(dep, {}).get("status") != "built" for dep in component.get("requires", [])):
                    raise RuntimeError("构建依赖尚未成功")
                wheel = cached(name, lambda: build_component(component, scratch, dependency_path), component_identity(component))
                # 只将明确声明的构建依赖放入临时环境，避免污染用户环境。
                if any(name in x.get("requires", []) for x in COMPONENTS):
                    run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(dependency_path), str(wheel)])
                built.append((component, wheel))
                report[name] = {"status": "built", "wheel": wheel.name}
            except Exception as exc:
                report[name] = {"status": "failed", "error": str(exc)}
                print(f"{name}: {exc}", file=sys.stderr)
            save_report()
        save_report()
        if any(x["status"] != "built" for x in report.values()):
            raise SystemExit("部分组件未通过构建；详见 build-report.json，不生成不完整正式 wheel")
        if args.component:
            if args.retain_stage:
                if selected_core and set(selected_core) != set(core_names):
                    raise RuntimeError("分组核心必须包含全部四项")
                retain_stage(output / "stage", core, built, stage_identity())
            if args.retain_core_diagnostic:
                diagnostic = output / "diagnostic-core"
                diagnostic.mkdir(exist_ok=True)
                shutil.copy2(core, diagnostic / core.name)
            print("诊断完成；未生成正式 wheel")
            return
        if not core or len(report) != len(COMPONENTS):
            raise RuntimeError("全量组件未齐全")
        try:
            pack_all(core, built, scratch / "package", output, scratch)
        except Exception as exc:
            (output / "pack-report.json").write_text(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False, indent=2), encoding="utf-8")
            raise
        (output / "pack-report.json").write_text(json.dumps({"status": "built", "wheel": next(output.glob("sindre_ext-*.whl")).name}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Windows 重定向输出可能使用 cp1252，不能让诊断中文导致构建失败。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    main()
