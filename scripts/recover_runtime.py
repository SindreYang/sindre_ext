"""从固定 SHA256 的历史纯 Python 资产恢复 TRELLIS.2 runtime 源码。"""
import argparse
from email.parser import Parser
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "trellis2_runtime-0.0.0-py3-none-any.whl"


def recover(target, *, archive_path=None):
    """恢复可重建的纯 Python 源码树，不执行归档中的代码。

    Args:
        target: 新源码目录。
        archive_path: 可选本地原始归档，必须匹配发布清单摘要。

    Returns:
        可用于 pip wheel 的源码目录。

    Raises:
        RuntimeError: 摘要、纯 Python 标记、目录安全或文件类型异常。
    """
    target = Path(target)
    manifest = json.loads((ROOT / "sindre_ext/manifest.json").read_text(encoding="utf-8"))
    asset = next(a for a in manifest["assets"] if a["name"] == FILENAME and a["tag"] == "1.0.0")
    if archive_path is None:
        with urlopen(asset["url"], timeout=60) as response:
            data = response.read(asset["size"] + 1)
    else:
        data = Path(archive_path).read_bytes()
    if len(data) != asset["size"] or hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise RuntimeError("TRELLIS runtime 归档完整性校验失败")
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / FILENAME
        archive.write_bytes(data)
        with zipfile.ZipFile(archive) as wheel:
            metadata = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                raise RuntimeError("归档缺少唯一 METADATA")
            info_dir = metadata[0].split("/")[0]
            info = Parser().parsestr(wheel.read(metadata[0]).decode("utf-8"))
            wheel_info = Parser().parsestr(wheel.read(info_dir + "/WHEEL").decode("utf-8"))
            if wheel_info.get("Root-Is-Purelib", "").lower() != "true" or wheel_info.get_all("Tag") != ["py3-none-any"]:
                raise RuntimeError("只允许从已验证纯 Python wheel 恢复源码")
            files = {}
            roots = set()
            for member in wheel.infolist():
                if member.is_dir():
                    continue
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename or ":" in member.filename or not path.parts:
                    raise RuntimeError("归档含非法路径")
                if path.parts[0] == info_dir:
                    if path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
                        files[Path("upstream_licenses", *path.parts[1:])] = wheel.read(member)
                    continue
                if path.parts[0].endswith(".data") or path.suffix.lower() in (".so", ".pyd", ".dll", ".dylib", ".a", ".lib", ".exe", ".pyc", ".pyo", ".pth"):
                    raise RuntimeError(f"不允许恢复原生二进制或自动执行文件: {path}")
                if path.parts[0].startswith(".") or path.parts[0] in ("setup.py", "pyproject.toml"):
                    raise RuntimeError(f"不安全的顶层文件: {path}")
                dest = Path(*path.parts)
                if dest in files:
                    raise RuntimeError(f"重复归档路径: {path}")
                files[dest] = wheel.read(member)
                if path.suffix == ".py":
                    roots.add(path.parts[0] if len(path.parts) > 1 else path.stem)
            if not roots:
                raise RuntimeError("没有可恢复的 Python 模块")
            target.mkdir(parents=True, exist_ok=False)
            for path, payload in files.items():
                dest = target / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
            # 包括 PEP 420 namespace 子包，避免遗漏没有 __init__.py 的模块目录。
            package_dirs = set()
            for path in files:
                if path.suffix == ".py" and len(path.parts) > 1:
                    package_dirs.update(path.parents)
            packages = sorted(".".join(p.parts) for p in package_dirs if p.parts)
            modules = sorted(p.stem for p in files if len(p.parts) == 1 and p.suffix == ".py")
            package_data = {}
            for path in files:
                if path.suffix == ".py" or path.parts[0] == "upstream_licenses":
                    continue
                for package in sorted(packages, key=len, reverse=True):
                    prefix = Path(*package.split("."))
                    if path.is_relative_to(prefix):
                        package_data.setdefault(package, []).append(path.relative_to(prefix).as_posix())
                        break
                else:
                    raise RuntimeError(f"未归属包的数据文件: {path}")
            kwargs = dict(name=info["Name"], version=info["Version"], packages=packages, py_modules=modules,
                          install_requires=info.get_all("Requires-Dist", []), package_data=package_data,
                          license_files=[str(p) for p in files if p.parts[0] == "upstream_licenses"])
            (target / "setup.py").write_text("from setuptools import setup\nsetup(**" + repr(kwargs) + ")\n", encoding="utf-8")
            print(json.dumps({"asset": FILENAME, "sha256": asset["sha256"], "roots": sorted(roots),
                              "packages": packages, "modules": modules, "files": len(files),
                              "requires": kwargs["install_requires"]}, ensure_ascii=False))
    return target


def verify(source, wheel_path):
    """逐文件核对重新构建的 wheel 与恢复的 Python 源码及资源。"""
    source = Path(source)
    expected = {
        p.relative_to(source).as_posix(): p.read_bytes()
        for p in source.rglob("*")
        if p.is_file() and p.relative_to(source).parts[0] not in ("build", "upstream_licenses")
        and not p.relative_to(source).parts[0].endswith(".egg-info")
        and p.relative_to(source).as_posix() != "setup.py"
    }
    with zipfile.ZipFile(wheel_path) as archive:
        actual = {n: archive.read(n) for n in archive.namelist()
                  if not n.endswith("/") and not n.split("/")[0].endswith(".dist-info")}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(n for n in expected.keys() & actual.keys() if expected[n] != actual[n])
    if missing or extra or changed:
        raise RuntimeError(f"runtime 重建内容不一致: missing={missing}, extra={extra}, changed={changed}")
    print(f"runtime payload verified: {len(expected)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.target, args.verify)
    else:
        recover(args.target, archive_path=args.archive)
