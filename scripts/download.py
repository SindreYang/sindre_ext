"""集中下载 Release 资产，默认保存到当前仓库目录。"""
import argparse
from pathlib import Path
from sindre_ext import download


def main():
    """解析下载范围，并输出已保存的文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name")
    parser.add_argument("--tag")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    for path in download(args.name, tag=args.tag, root=args.root, allow_unverified=args.allow_unverified):
        print(path)


if __name__ == "__main__":
    main()
