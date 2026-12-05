"""直接检查已安装统一 wheel 的 CUDA cubin/PTX 架构，不依赖显卡。"""
import argparse
import json
from pathlib import Path
import re
import subprocess

TARGETS = (86, 89, 120)
CORE = ("pointops", "pointops2", "pointgroup_ops", "diso")


def parse_arches(output):
    """提取 cuobjdump 文件清单的架构，保留 a/f 等专用后缀。"""
    return sorted(set(re.findall(r"(?<![A-Za-z0-9])(?:sm|compute)_(\d{2,3}[a-z]?)(?![A-Za-z0-9])",
                                 output, flags=re.IGNORECASE)))


def covers(cubins, target):
    """普通 cubin 只允许同一 major 的向上 minor 兼容；不将专用架构视为通用。"""
    return any(s.isdigit() and int(s) // 10 == target // 10 and int(s) <= target
               for s in cubins)


def inspect_binary(tool, path):
    """分别读取原生机器码和 PTX；CPU 动态库无设备代码是正常情况。"""
    result = {}
    for key, option in (("cubin", "--list-elf"), ("ptx", "--list-ptx")):
        proc = subprocess.run([str(tool), option, str(path)], capture_output=True,
                              text=True, errors="replace", timeout=180)
        output = proc.stdout + "\n" + proc.stderr
        if proc.returncode and not re.search(r"(?:does not contain|could not find any|no)\s+(?:device code|elf|ptx)", output, re.I):
            raise RuntimeError(f"{path}: {option}: {output[-1000:]}")
        result[key] = parse_arches(output)
    result["missing_native"] = [f"sm_{t}" for t in TARGETS if not covers(result["cubin"], t)]
    return result


def is_binary(path):
    name = Path(path).name.lower()
    return name.endswith((".so", ".pyd", ".dll")) or ".so." in name


def audit(root, tool):
    """按组件记录机器码覆盖；不把多个架构之并集等同于每个算子可用。"""
    root = Path(root).resolve()
    records = json.loads((root / "sindre_ext/_bundled.json").read_text(encoding="utf-8"))
    files = {name: [p for p in record["files"] if is_binary(p)]
             for name, record in records.items()}
    for name in CORE:
        files[name] = [p.relative_to(root).as_posix()
                       for p in (root / "sindre_ext" / name).glob("_C*") if p.is_file() and is_binary(p)]
    report = {}
    for name, paths in files.items():
        binaries = {}
        for rel in sorted(set(paths)):
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise RuntimeError(f"wheel native file missing or outside package: {rel}")
            try:
                binaries[rel] = inspect_binary(tool, path)
            except Exception as exc:
                binaries[rel] = {"error": str(exc)}
        device = [x for x in binaries.values() if x.get("cubin") or x.get("ptx")]
        union = sorted({s for x in device for s in x.get("cubin", [])})
        missing = [f"sm_{t}" for t in TARGETS if not covers(union, t)]
        errors = any("error" in x for x in binaries.values())
        partial = [rel for rel, x in binaries.items() if (x.get("cubin") or x.get("ptx")) and x.get("missing_native")]
        report[name] = {"native_arches": union, "missing_native": missing, "partial_binaries": partial,
                        "binaries": binaries, "status": "inspect_error" if errors else
                        ("no_device_code" if not device else ("missing_arch" if missing else
                         ("partial_binary_coverage" if partial else "covered")))}
        print("CUDA ARCH", name, report[name]["status"], union, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="统一 wheel 安装目录")
    parser.add_argument("--cuobjdump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="所有组件至少存在覆盖三个目标的原生机器码，否则失败")
    args = parser.parse_args()
    if not args.cuobjdump.is_file():
        raise FileNotFoundError(args.cuobjdump)
    report = audit(args.root, args.cuobjdump)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # 专用二进制可能合理缺失某架构，必须另行审查其运行时分派；不可用此报告代替 GPU 实测。
    if args.strict and any(x["status"] in ("missing_arch", "no_device_code", "inspect_error") for x in report.values()):
        raise SystemExit("存在尚未确认三架构原生机器码的组件；详见审计报告")


if __name__ == "__main__":
    main()
