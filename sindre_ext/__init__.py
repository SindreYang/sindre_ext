"""统一原生 CUDA 扩展入口；仅在调用扩展时加载 Torch 与对应二进制。"""
import importlib
import json
from pathlib import Path

from .manager import check, download, get_environment, get_extensions, get_installed, is_available
from .compatibility import get_gpu_compatibility, require_gpu_feature

__all__ = ["check", "download", "get_environment", "get_extensions", "get_installed", "is_available", "get_gpu_compatibility", "require_gpu_feature"]


def _check_abi():
    """拒绝未经构建或 Torch/CUDA ABI 不匹配的原生导入。"""
    info = Path(__file__).with_name("_build_info.json")
    if not info.is_file():
        raise ImportError("请先编译并安装 sindre_ext 原生 wheel")
    import torch
    expected = json.loads(info.read_text(encoding="utf-8"))
    if str(torch.__version__) != expected["torch"] or torch.version.cuda != expected["cuda"]:
        raise ImportError(f"Torch/CUDA ABI 不匹配，wheel 构建环境: {expected}")


def _check_module_origin(spec, root, target, files):
    """验证普通模块和 namespace package 均来自本次统一 wheel。"""
    if spec is None:
        raise ImportError(f"{target}: 模块不存在")
    root = Path(root).resolve()
    if spec.origin:
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(root) or origin.relative_to(root).as_posix() not in files:
            raise ImportError(f"{target}: 模块入口不属于统一 wheel")
        return
    locations = spec.submodule_search_locations
    expected = root.joinpath(*target.split(".")).resolve()
    prefix = expected.relative_to(root).as_posix() + "/"
    if not locations or [Path(p).resolve() for p in locations] != [expected]:
        raise ImportError(f"{target}: namespace 路径不属于统一 wheel")
    if not any(p.startswith(prefix) and (root / p).is_file() for p in files):
        raise ImportError(f"{target}: namespace 无登记文件")


def __getattr__(name):
    """返回同一 wheel 内的原生扩展，不回退外部同名包。

    Args:
        name: 扩展名称。

    Returns:
        已加载的内部扩展模块。

    Raises:
        AttributeError: 未登记模块。
        ImportError: 未构建或 Torch/CUDA ABI 不匹配。
    """
    extensions = get_extensions()
    if name not in extensions:
        raise AttributeError(name)
    _check_abi()
    target = extensions[name]
    if not target.startswith("sindre_ext."):
        records_path = Path(__file__).with_name("_bundled.json")
        if not records_path.is_file():
            raise ImportError(f"{name} 未集成到当前 wheel")
        records = json.loads(records_path.read_text(encoding="utf-8"))
        record = records.get(name)
        if not record:
            raise ImportError(f"{name} 未集成到当前 wheel")
        # 不接受来自其他环境或源码目录的同名扩展。
        from importlib.util import find_spec
        spec = find_spec(target)
        root = Path(__file__).resolve().parent.parent
        _check_module_origin(spec, root, target, record.get("files", []))
    module = importlib.import_module(target)
    globals()[name] = module
    return module
