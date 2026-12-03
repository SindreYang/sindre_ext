"""显式安装已登记且唯一匹配的扩展。"""
import argparse
from pathlib import Path
from sindre_ext import install


def main():
    """读取扩展选择并执行安装。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--tag")
    parser.add_argument("--filename")
    parser.add_argument("--allow-legacy", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(install(args.name, tag=args.tag, filename=args.filename, allow_legacy=args.allow_legacy, root=args.root))


if __name__ == "__main__":
    main()
