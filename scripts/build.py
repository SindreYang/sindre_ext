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

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = json.loads((ROOT / "library/components.json").read_text(encoding="utf-8"))["components"]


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
        run(["git", "-C", str(checkout), "remote", "add", "origin", "https://github.com/" + source["repo"] + ".git"])
        run(["git", "-C", str(checkout), "fetch", "--depth", "1", "origin", source["ref"]])
        run(["git", "-C", str(checkout), "checkout", "--detach", source["ref"]])
        run(["git", "-C", str(checkout), "submodule", "update", "--init", "--recursive"])
        path = checkout / source["path"]
    else:
        path = ROOT / source["path"]
    if not path.is_dir():
        raise RuntimeError(component.get("blocker", f"缺少源码: {path}"))
    return path


def build_component(component, scratch, dependency_path):
    """调用上游构建系统，临时产物仅用于同一次统一打包。"""
    name = component["name"]
    src = get_source(component, scratch)
    output = scratch / "intermediate" / name
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(component.get("env", {}))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(dependency_path), env.get("PYTHONPATH")]))
    if name in ("spconv", "cumm"):
        import torch
        env["CUMM_CUDA_VERSION"] = torch.version.cuda
    if component.get("adapter") == "mesh_inpaint":
        # 上游只提供 C++ 文件；创建临时 pybind11 构建入口。
        adapter = scratch / "mesh_inpaint"
        adapter.mkdir()
        shutil.copy2(src / "mesh_inpaint_processor.cpp", adapter)
        (adapter / "setup.py").write_text(
            'from setuptools import setup\nfrom pybind11.setup_helpers import Pybind11Extension\n'
            'setup(name="mesh_inpaint_processor",version="1.0.0",ext_modules=[Pybind11Extension("mesh_inpaint_processor",["mesh_inpaint_processor.cpp"],cxx_std=17)])\n',
            encoding="utf-8")
        src = adapter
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
    if component.get("adapter") == "open3d":
        build = scratch / "open3d-build"
        run(["cmake", "-S", str(src), "-B", str(build), "-DBUILD_CUDA_MODULE=ON",
             "-DBUILD_PYTHON_MODULE=ON", "-DBUILD_GUI=OFF", "-DBUILD_UNIT_TESTS=OFF",
             "-DBUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release",
             "-DPython3_EXECUTABLE=" + sys.executable], env=env)
        run(["cmake", "--build", str(build), "--target", "pip-package", "--config", "Release"], env=env)
        found = list(build.rglob("open3d-*.whl"))
        if len(found) != 1:
            raise RuntimeError(f"Open3D wheel 数量异常: {found}")
        shutil.copy2(found[0], output)
    else:
        run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
             "--no-cache-dir", "--no-binary", ":all:", "--wheel-dir", str(output), str(src)], env=env)
    wheels = list(output.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"{name}: 预期单一临时构建产物")
    if name == "bitsandbytes":
        with zipfile.ZipFile(wheels[0]) as archive:
            for suffix in ("cpu", "cuda"+cuda.replace(".", "")):
                if not any(Path(p).stem == "libbitsandbytes_"+suffix and Path(p).suffix in (".so", ".dll") for p in archive.namelist()):
                    raise RuntimeError("bitsandbytes wheel 缺少动态库: "+suffix)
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
                "requires": info.get_all("Requires-Dist", []), "roots": sorted(roots)}


def pack_all(core, built, target, output, scratch):
    """将源码构建的中间产物重新打包为单个 distribution 并重建 RECORD。"""
    unpack_wheel(core, target)
    records = {}
    for component, wheel in built:
        records[component["name"]] = unpack_wheel(wheel, target, component)
        module = component["module"].split(".")[0]
        if not any(p == module or p.startswith(module + ".") for p in records[component["name"]]["roots"]):
            raise RuntimeError(f"缺少预期导入模块: {component['name']} -> {module}")
    info_dir = next(target.glob("sindre_ext-*.dist-info"))
    meta = info_dir / "METADATA"
    info = Parser().parsestr(meta.read_text(encoding="utf-8"))
    bundled = {canonicalize_name(x["distribution"]) for x in records.values()}
    bundled.update(canonicalize_name(x) for x in ("cumm", "spconv"))
    existing = info.get_all("Requires-Dist", [])
    for record in records.values():
        for req in record["requires"]:
            parsed = Requirement(req)
            if canonicalize_name(parsed.name) not in bundled and req not in existing:
                # 上游 extras 不能默默绑定到主包的 extras。
                if parsed.marker and "extra" in str(parsed.marker):
                    continue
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


def main():
    """全量构建并汇总失败；单模块诊断绝不输出正式 wheel。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "wheels" / "unified")
    parser.add_argument("--component", action="append", choices=[x["name"] for x in COMPONENTS])
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for component in COMPONENTS:
            print(component["name"], component["source"])
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    chosen = set(args.component or [c["name"] for c in COMPONENTS])
    while True:
        previous = set(chosen)
        for component in COMPONENTS:
            if component["name"] in chosen:
                chosen.update(component.get("requires", []))
        if chosen == previous:
            break
    report = {}
    with tempfile.TemporaryDirectory(prefix="sindre-ext-build-") as temp:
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
                run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                     "--no-cache-dir", "--wheel-dir", str(core_output), str(ROOT)], env=core_env)
                wheels = list(core_output.glob("sindre_ext-*.whl"))
                if len(wheels) != 1:
                    raise RuntimeError("核心 wheel 数量错误")
                core = wheels[0]
                with zipfile.ZipFile(core) as z:
                    for name in selected_core:
                        if not any(p.startswith(f"sindre_ext/{name}/_C") and p.endswith((".so", ".pyd")) for p in z.namelist()):
                            raise RuntimeError(f"缺少核心原生模块: {name}")
                report.update({name: {"status": "built"} for name in selected_core})
            except Exception as exc:
                report.update({name: {"status": "failed", "error": str(exc)} for name in selected_core})
        for component in COMPONENTS:
            name = component["name"]
            if name not in chosen or component["source"].get("core"):
                continue
            try:
                if any(report.get(dep, {}).get("status") != "built" for dep in component.get("requires", [])):
                    raise RuntimeError("构建依赖尚未成功")
                wheel = build_component(component, scratch, dependency_path)
                # 只将明确声明的构建依赖放入临时环境，避免污染用户环境。
                if any(name in x.get("requires", []) for x in COMPONENTS):
                    run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(dependency_path), str(wheel)])
                built.append((component, wheel))
                report[name] = {"status": "built", "wheel": wheel.name}
            except Exception as exc:
                report[name] = {"status": "failed", "error": str(exc)}
                print(f"{name}: {exc}", file=sys.stderr)
        (output / "build-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if any(x["status"] != "built" for x in report.values()):
            raise SystemExit("部分组件未通过构建；详见 build-report.json，不生成不完整正式 wheel")
        if args.component:
            print("诊断完成；未生成正式 wheel")
            return
        if not core or len(report) != len(COMPONENTS):
            raise RuntimeError("全量组件未齐全")
        pack_all(core, built, scratch / "package", output, scratch)


if __name__ == "__main__":
    main()
