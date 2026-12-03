"""不依赖 CUDA 的统一 wheel 打包回归。"""
import csv
from email.parser import Parser
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.build import pack_all, unpack_wheel


class PackTest(unittest.TestCase):
    """使用最小 wheel 验证统一打包规则。"""

    def make_wheel(self, root, name, version, files, requires=()):
        info = f"{name}-{version}.dist-info"
        path = root / f"{name}-{version}-py3-none-any.whl"
        metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        metadata += "".join(f"Requires-Dist: {req}\n" for req in requires)
        with zipfile.ZipFile(path, "w") as z:
            for filename, body in files.items():
                z.writestr(filename, body)
            z.writestr(info + "/METADATA", metadata + "\n")
            z.writestr(info + "/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            z.writestr(info + "/RECORD", "")
        return path

    def build(self, root, requirement):
        core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
        cumm = self.make_wheel(root, "cumm_cu128", "0.7.13", {"cumm/__init__.py": ""})
        spconv = self.make_wheel(root, "spconv_cu128", "2.3.8",
                                 {"spconv/__init__.py": ""}, [requirement, "numpy>=1.24"])
        output = root / "output"
        output.mkdir()
        pack_all(core, [({"name": "cumm", "module": "cumm"}, cumm),
                        ({"name": "spconv", "module": "spconv"}, spconv)],
                 root / "package", output, root)
        return next(output.glob("*.whl"))

    def test_single_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.build(Path(directory), "cumm-cu128>=0.7.11,<0.8.0")
            with zipfile.ZipFile(path) as z:
                records = json.loads(z.read("sindre_ext/_bundled.json"))
                self.assertEqual(records["cumm"]["files"], ["cumm/__init__.py"])
                self.assertEqual(records["spconv"]["version"], "2.3.8")
                meta = Parser().parsestr(z.read("sindre_ext-2.0.0.dist-info/METADATA").decode())
                self.assertEqual(meta.get_all("Requires-Dist"), ["numpy>=1.24"])
                self.assertEqual([p for p in z.namelist() if p.endswith(".dist-info/METADATA")],
                                 ["sindre_ext-2.0.0.dist-info/METADATA"])
                record = list(csv.reader(io.StringIO(z.read("sindre_ext-2.0.0.dist-info/RECORD").decode())))
                self.assertEqual({r[0] for r in record}, set(z.namelist()))

    def test_incompatible_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "不兼容"):
                self.build(Path(directory), "cumm-cu128>=0.8.0")

    def test_file_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.make_wheel(root, "first", "1.0", {"same.py": "first"})
            b = self.make_wheel(root, "second", "1.0", {"same.py": "second"})
            unpack_wheel(a, root / "package", {"name": "first"})
            with self.assertRaisesRegex(RuntimeError, "文件冲突"):
                unpack_wheel(b, root / "package", {"name": "second"})


if __name__ == "__main__":
    unittest.main()
