"""Release 清单、环境诊断、校验下载及显式安装。"""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename, canonicalize_name

_MANIFEST = Path(__file__).with_name("manifest.json")
_DEFAULT_ROOT = Path.home() / ".cache" / "sindre_ext"


def _manifest():
    """读取随包分发的固定 Release 清单。

    Returns:
        JSON 字典。
    """
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


def get_extensions():
    """获取已登记的扩展名及上游导入名。

    Returns:
        扩展映射字典。
    """
    return _manifest()["extensions"]


def get_environment():
    """读取当前 Python、Torch、CUDA 构建版本和 GPU 架构。

    Returns:
        环境字典；Torch 未安装时相关字段为 None。
    """
    info = {"python": f"cp{sys.version_info.major}{sys.version_info.minor}",
            "platform": sys.platform, "machine": platform.machine(),
            "torch": None, "cuda": None, "gpu_arch": []}
    try:
        import torch
    except ImportError:
        return info
    info.update(torch=str(torch.__version__), cuda=torch.version.cuda)
    if torch.cuda.is_available():
        info["gpu_arch"] = sorted({f"sm{a}{b}" for a, b in
                                   (torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))})
    return info


def is_available(name):
    """检查扩展能否真正导入，而非只检查包名。

    Args:
        name: 已登记的扩展名。

    Returns:
        导入成功返回 True。
    """
    if name not in get_extensions():
        raise ValueError(f"未知扩展: {name}")
    try:
        importlib.import_module(get_extensions()[name])
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def get_installed():
    """检查扩展模块是否可被 Python 找到，不加载 CUDA 扩展。

    Returns:
        已发现的扩展名列表；不代表原生 ABI 可用。
    """
    return [name for name, module in get_extensions().items()
            if importlib.util.find_spec(module) is not None]


def check():
    """汇总环境、已安装扩展及实际导入状态。

    Returns:
        诊断字典。
    """
    installed = get_installed()
    return {"environment": get_environment(), "installed": installed,
            "available": {name: is_available(name) for name in installed}}


def _safe_component(value):
    """验证缓存路径组件不包含目录穿越。

    Args:
        value: 路径组件。

    Returns:
        原始安全字符串。
    """
    if not value or value in (".", "..") or any(c in value for c in ("/", "\\", ":")):
        raise ValueError(f"非法路径组件: {value}")
    return value


def _path(asset, root):
    """根据经过验证的环境元数据或历史归档生成目标路径。

    Args:
        asset: 清单条目。
        root: 缓存根目录。

    Returns:
        本地文件路径。
    """
    kind = asset["kind"]
    env = asset.get("environment")
    if kind == "wheel" and env:
        parts = ["wheels", env["python"], "torch"+env["torch"],
                 "cu"+env["cuda"].replace(".", ""), env["platform"], env["machine"]]
    else:
        parts = [{"wheel":"wheels", "model":"models", "archive":"archives"}[kind]]
        if kind == "wheel":
            parts.append("legacy")
    return Path(root).joinpath(*map(_safe_component, parts+[asset["tag"], asset["name"]]))


def _valid(path, asset):
    """验证文件大小及发布方 SHA256。

    Args:
        path: 本地文件路径。
        asset: 清单条目。

    Returns:
        大小和 SHA256 同时匹配时为 True。
    """
    if not asset.get("sha256") or not path.is_file() or path.stat().st_size != asset["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == asset["sha256"] if hasattr(hashlib, "file_digest") else _digest(stream) == asset["sha256"]


def _digest(stream):
    """计算文件流 SHA256，兼容 Python 3.10。

    Args:
        stream: 二进制文件流。

    Returns:
        十六进制摘要。
    """
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _matches(name, asset):
    """匹配扩展名称及其已知发行包别名。

    Args:
        name: 扩展名，None 表示所有资源。
        asset: 清单条目。

    Returns:
        是否匹配。
    """
    if name is None:
        return True
    if name == asset["name"]:
        return True
    if asset["kind"] != "wheel":
        return False
    dist = canonicalize_name(parse_wheel_filename(asset["name"])[0])
    target = canonicalize_name(name)
    return dist == target or (target in ("spconv", "cumm") and dist.startswith(target+"-cu"))


def download(name=None, *, tag=None, root=None, allow_unverified=False):
    """下载指定扩展或全部历史 Release 资产，不自动安装。

    Args:
        name: 扩展名称或非 wheel 文件名，None 表示全部。
        tag: 指定 Release 标签，None 表示全部。
        root: 缓存根目录。
        allow_unverified: 显式允许下载缺少上游 SHA256 的历史压缩包。

    Returns:
        已下载或已验证的本地文件路径列表。

    Raises:
        ValueError: 未找到匹配资源或缺少必要校验信息。
        RuntimeError: 下载内容校验失败。
    """
    root = Path(root or os.getenv("SINDRE_EXT_CACHE", str(_DEFAULT_ROOT)))
    assets = [a for a in _manifest()["assets"] if (tag is None or a["tag"] == tag) and _matches(name, a)]
    if not assets:
        raise ValueError("没有匹配的 Release 资源")
    paths = []
    for asset in assets:
        if not asset["sha256"] and not allow_unverified:
            continue
        target = _path(asset, root)
        if _valid(target, asset):
            paths.append(target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                with urlopen(asset["url"], timeout=60) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
            if temporary.stat().st_size != asset["size"] or (asset["sha256"] and not _valid(temporary, asset)):
                raise RuntimeError(f"下载校验失败: {asset['name']}")
            temporary.replace(target)
            paths.append(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if not paths:
        raise ValueError("没有可校验的资源；历史无摘要资源需显式 allow_unverified=True")
    return paths


def install(name, *, tag=None, root=None, filename=None, allow_legacy=False):
    """显式安装唯一匹配的已验证 wheel，禁止猜测历史 ABI。

    Args:
        name: 扩展名称。
        tag: Release 标签。
        root: 缓存目录。
        filename: 精确 wheel 文件名；历史包必须显式指定。
        allow_legacy: 允许手动选择未确认 Torch/CUDA ABI 的历史包。

    Returns:
        已安装 wheel 路径。

    Raises:
        ValueError: 没有唯一兼容的 wheel。
        subprocess.CalledProcessError: pip 安装失败。
    """
    tags = set(sys_tags())
    env = get_environment()
    candidates = []
    for asset in _manifest()["assets"]:
        if asset["kind"] != "wheel" or not asset["sha256"] or not _matches(name, asset):
            continue
        if tag is not None and asset["tag"] != tag:
            continue
        if filename is not None and asset["name"] != filename:
            continue
        if not tags.intersection(parse_wheel_filename(asset["name"])[3]):
            continue
        expected = asset.get("environment")
        if expected is None:
            if not (allow_legacy and filename and tag):
                continue
        elif not all(env.get(key) == expected.get(key) for key in ("python", "torch", "cuda", "platform", "machine")):
            continue
        elif not set(env["gpu_arch"]).issubset(expected.get("gpu_arch", [])):
            continue
        candidates.append(asset)
    if len(candidates) != 1:
        raise ValueError("没有唯一的已验证兼容 wheel；历史包需指定 tag、filename、allow_legacy=True")
    asset = candidates[0]
    paths = download(asset["name"], tag=asset["tag"], root=root)
    path = next(p for p in paths if p.name == asset["name"])
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(path)], check=True)
    return path
