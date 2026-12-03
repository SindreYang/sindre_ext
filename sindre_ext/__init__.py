"""统一导入与管理 PyTorch/CUDA 扩展；导入本包不会安装或加载 Torch。"""
import importlib

from .manager import check, download, get_environment, get_extensions, get_installed, install, is_available

__all__ = ["check", "download", "get_environment", "get_extensions", "get_installed", "install", "is_available"]


def __getattr__(name):
    """按需返回上游模块，保留原生 API。

    Args:
        name: 扩展模块名称。

    Returns:
        原生 Python 模块对象。

    Raises:
        AttributeError: 未登记的扩展。
        ImportError: 扩展未安装或加载失败。
    """
    extensions = get_extensions()
    if name not in extensions:
        raise AttributeError(name)
    try:
        module = importlib.import_module(extensions[name])
    except ImportError as exc:
        raise ImportError(f"无法加载 {name}；请检查安装及 CUDA/Torch 兼容性: {exc}") from exc
    globals()[name] = module
    return module
