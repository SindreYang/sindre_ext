"""统一原生 CUDA 扩展入口；仅在调用扩展时加载 Torch 与对应二进制。"""
import importlib
import json
from pathlib import Path

from .manager import check, download, get_environment, get_extensions, get_installed, is_available

__all__ = ["check", "download", "get_environment", "get_extensions", "get_installed", "is_available"]


def _check_abi():
    """拒绝未经构建或 Torch/CUDA ABI 不匹配的原生导入。"""
    info = Path(__file__).with_name("_build_info.json")
    if not info.is_file():
        raise ImportError("请先编译并安装 sindre_ext 原生 wheel")
    import torch
    expected = json.loads(info.read_text(encoding="utf-8"))
    if str(torch.__version__) != expected["torch"] or torch.version.cuda != expected["cuda"]:
        raise ImportError(f"Torch/CUDA ABI 不匹配，wheel 构建环境: {expected}")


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
        if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(root):
            raise ImportError(f"{name} 并非统一 wheel 中的模块")
        relative = Path(spec.origin).resolve().relative_to(root).as_posix()
        if relative not in record.get("files", []):
            raise ImportError(f"{name} 的入口文件未登记在统一 wheel: {relative}")
    module = importlib.import_module(target)
    globals()[name] = module
    return module
