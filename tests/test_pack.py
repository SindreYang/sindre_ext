"""不依赖 CUDA 的统一 wheel 打包回归。"""
import csv
from importlib.machinery import ModuleSpec
from sindre_ext import _check_module_origin
from email.parser import Parser
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.build import pack_all, unpack_wheel, retain_stage, load_stages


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

    def test_windows_nvdiffrast_uses_bundled_wheel_version(self):
        pinned_lookup = (
            "from importlib.metadata import version\n\n"
            "__version__ = version(__package__ or 'nvdiffrast')\n"
        )
        for platform, init in (("win32", pinned_lookup), ("linux", pinned_lookup),
                               ("win32", pinned_lookup.replace("'nvdiffrast'", "'other'"))):
            with self.subTest(platform=platform, changed_source=init != pinned_lookup):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
                    ext = self.make_wheel(root, "nvdiffrast", "0.4.0+test",
                                          {"nvdiffrast/__init__.py": init})
                    output = root / "output"
                    output.mkdir()
                    with patch("scripts.build.sys", SimpleNamespace(platform=platform, executable=sys.executable)):
                        args = (core, [({"name": "nvdiffrast", "module": "nvdiffrast"}, ext)],
                                root / "package", output, root)
                        if init != pinned_lookup:
                            with self.assertRaisesRegex(RuntimeError, "version source changed"):
                                pack_all(*args)
                            self.assertEqual(list(output.glob("*.whl")), [])
                            continue
                        pack_all(*args)
                    wheel = next(output.glob("*.whl"))
                    with zipfile.ZipFile(wheel) as z:
                        original = z.read("sindre_ext/_upstream_metadata/nvdiffrast/METADATA").decode()
                        self.assertEqual(Parser().parsestr(original)["Version"], "0.4.0+test")
                        self.assertEqual([p for p in z.namelist() if p.endswith(".dist-info/METADATA")],
                                         ["sindre_ext-2.0.0.dist-info/METADATA"])
                        if platform == "linux":
                            self.assertEqual(z.read("nvdiffrast/__init__.py").decode(), pinned_lookup)
                            continue
                    subprocess.run(
                        [sys.executable, "-I", "-c",
                         "import sys; sys.path.insert(0, sys.argv[1]); import nvdiffrast; "
                         "assert nvdiffrast.__version__ == '0.4.0+test'", str(wheel)],
                        check=True,
                    )

    def test_windows_flex_gemm_import_preserves_gpu_behavior(self):
        root_init = (
            "USE_AUTOTUNE_CACHE = True\n"
            "from . import kernels\nfrom . import ops\nfrom . import utils\n\n\n"
            "if USE_AUTOTUNE_CACHE:\n    utils.load_autotune_cache()\n"
        )
        kernel_init = "from . import triton\nfrom . import cuda\n"
        runtime = """
import importlib
import sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
gpu = sys.argv[2] == 'gpu'
calls = []
def device():
    calls.append('selection')
    if not gpu:
        raise RuntimeError('original missing CUDA driver')
    return 'test-device'
sys.modules['torch'] = SimpleNamespace(cuda=SimpleNamespace(
    is_available=lambda: gpu, get_device_name=device))
import o_voxel
import flex_gemm
assert 'flex_gemm.kernels.cuda' in sys.modules
assert callable(o_voxel.grid_sample_3d)
assert flex_gemm.utils.calls == (['cache'] if gpu else [])
assert calls == (['selection'] if gpu else [])
if gpu:
    assert flex_gemm.kernels.triton.device == 'test-device'
    assert calls == ['selection']
else:
    assert 'flex_gemm.kernels.triton' not in sys.modules
    try:
        flex_gemm.kernels.triton
    except RuntimeError as exc:
        assert str(exc) == 'original missing CUDA driver'
    else:
        raise AssertionError('Triton use should report its original driver error')
    assert calls == ['selection']
"""
        for platform, kernel in (("win32", kernel_init), ("linux", kernel_init),
                                 ("win32", kernel_init + "# upstream changed\n")):
            with self.subTest(platform=platform, changed_source=kernel != kernel_init):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
                    flex = self.make_wheel(root, "flex_gemm", "0.0.1", {
                        "flex_gemm/__init__.py": root_init,
                        "flex_gemm/kernels/__init__.py": kernel,
                        "flex_gemm/kernels/cuda.py": "",
                        "flex_gemm/kernels/triton.py": "import torch\ndevice = torch.cuda.get_device_name()\n",
                        "flex_gemm/ops/__init__.py": "",
                        "flex_gemm/ops/grid_sample.py": "def grid_sample_3d(): pass\n",
                        "flex_gemm/utils.py": "calls = []\ndef load_autotune_cache(): calls.append('cache')\n",
                    })
                    voxel = self.make_wheel(root, "o_voxel", "0.0.1", {
                        "o_voxel/__init__.py": "from flex_gemm.ops.grid_sample import grid_sample_3d\n",
                    })
                    built = [({"name": "flex_gemm", "module": "flex_gemm"}, flex),
                             ({"name": "o_voxel", "module": "o_voxel"}, voxel)]
                    output = root / "output"
                    output.mkdir()
                    with patch("scripts.build.sys", SimpleNamespace(platform=platform, executable=sys.executable)):
                        args = (core, built, root / "package", output, root)
                        if kernel != kernel_init:
                            with self.assertRaisesRegex(RuntimeError, "FlexGEMM import source changed"):
                                pack_all(*args)
                            self.assertEqual(list(output.glob("*.whl")), [])
                            continue
                        pack_all(*args)
                    wheel = next(output.glob("*.whl"))
                    if platform == "linux":
                        with zipfile.ZipFile(wheel) as z:
                            self.assertEqual(z.read("flex_gemm/__init__.py").decode(), root_init)
                            self.assertEqual(z.read("flex_gemm/kernels/__init__.py").decode(), kernel_init)
                        continue
                    for mode in ("cpu", "gpu"):
                        subprocess.run([sys.executable, "-I", "-c", runtime, str(wheel), mode], check=True)

    def test_incompatible_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "不兼容"):
                self.build(Path(directory), "cumm-cu128>=0.8.0")

    def test_fixed_git_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
            ref = "a" * 40
            a = self.make_wheel(root, "cumesh", "0.0.1", {"cumesh/__init__.py": ""})
            b = self.make_wheel(root, "o_voxel", "0.0.1", {"o_voxel/__init__.py": ""},
                                ["cumesh @ git+https://github.com/JeffreyXiang/CuMesh.git"])
            output = root / "output"
            output.mkdir()
            provider = {"name": "cumesh", "module": "cumesh", "source": {"repo": "JeffreyXiang/CuMesh", "ref": ref}}
            consumer = {"name": "o_voxel", "module": "o_voxel", "requires": ["cumesh"]}
            pack_all(core, [(provider, a), (consumer, b)], root / "package", output, root)
            with zipfile.ZipFile(next(output.glob("*.whl"))) as z:
                meta = Parser().parsestr(z.read("sindre_ext-2.0.0.dist-info/METADATA").decode())
                self.assertFalse(meta.get_all("Requires-Dist"))
            consumer["requires"] = []
            with self.assertRaisesRegex(RuntimeError, "未批准"):
                pack_all(core, [(provider, a), (consumer, b)], root / "package2", output, root)

    def test_namespace_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "simple_knn"
            package.mkdir()
            (package / "_C.so").touch()
            spec = ModuleSpec("simple_knn", None, is_package=True)
            spec.submodule_search_locations = [str(package)]
            _check_module_origin(spec, root, "simple_knn", ["simple_knn/_C.so"])
            spec.submodule_search_locations.append(str(root / "foreign"))
            with self.assertRaises(ImportError):
                _check_module_origin(spec, root, "simple_knn", ["simple_knn/_C.so"])

    def test_simple_knn_namespace_isolation(self):
        from importlib.machinery import PathFinder
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
            knn = self.make_wheel(root, "simple_knn", "0.0.0", {"simple_knn/_C.so": "test placeholder"})
            output = root / "output"
            output.mkdir()
            package = root / "package"
            pack_all(core, [({"name": "simple_knn", "module": "simple_knn"}, knn)], package, output, root)
            external = root / "external"
            (external / "simple_knn").mkdir(parents=True)
            spec = PathFinder.find_spec("simple_knn", [str(package), str(external)])
            self.assertEqual(list(spec.submodule_search_locations), [str(package / "simple_knn")])
            records = json.loads((package / "sindre_ext/_bundled.json").read_text(encoding="utf-8"))
            _check_module_origin(spec, package, "simple_knn", records["simple_knn"]["files"])
            with zipfile.ZipFile(next(output.glob("*.whl"))) as z:
                self.assertIn("simple_knn/__init__.py", z.namelist())

    def test_stage_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            core = self.make_wheel(root, "sindre_ext", "2.0.0", {"sindre_ext/__init__.py": ""})
            ext = self.make_wheel(root, "example", "1.0", {"example.py": ""})
            stages = root / "stages"
            stages.mkdir()
            identity = {"commit": "abc", "arch": "8.6;8.9;12.0+PTX"}
            retain_stage(stages / "core", core, [], identity)
            retain_stage(stages / "other", None, [({"name": "example"}, ext)], identity)
            expected = {"_core", "example"}
            found = load_stages(stages, identity, expected)
            self.assertEqual(set(found), expected)
            with self.assertRaisesRegex(RuntimeError, "不一致"):
                load_stages(stages, {"commit": "other"}, expected)
            with self.assertRaisesRegex(RuntimeError, "不齐全"):
                load_stages(stages, identity, expected | {"missing"})
            found["example"].write_bytes(b"corrupted")
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                load_stages(stages, identity, expected)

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
