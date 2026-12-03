"""显式下载历史 Release 资源；默认不下载全部。"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sindre_ext import download


def main():
    """读取下载选择并输出已校验文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name")
    parser.add_argument("--tag")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    if not (args.name or args.tag or args.all):
        parser.error("请指定 --name、--tag 或 --all")
    for path in download(args.name, tag=args.tag, root=args.root, allow_unverified=args.allow_unverified):
        print(path)


if __name__ == "__main__":
    main()
