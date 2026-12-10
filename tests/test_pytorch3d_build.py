"""PyTorch3D 构建前置校验：无 CUDA/编译器的离线测试。"""
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.build import configure_pytorch3d_cuda, check_pytorch3d_wheel


class PyTorch3DBuildTest(unittest.TestCase):
    def test_cuda_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nvcc = root / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
            nvcc.parent.mkdir()
            nvcc.touch()
            torch = SimpleNamespace(version=SimpleNamespace(cuda="12.8"), __version__="2.7.1+cu128")
            cpp = SimpleNamespace(CUDA_HOME=str(root))
            torch.utils = SimpleNamespace(cpp_extension=cpp)
            modules = {"torch": torch, "torch.utils": torch.utils,
                       "torch.utils.cpp_extension": cpp}
            env = {"TORCH_CUDA_ARCH_LIST": "8.6;8.9;12.0+PTX",
                   "FORCE_CUDA": "0", "PYTORCH3D_NO_EXTENSION": "1",
                   "PYTORCH3D_FORCE_NO_CUDA": "1"}
            with patch.dict(sys.modules, modules), patch("scripts.build.subprocess.check_output", return_value="Cuda compilation tools, release 12.8, V12.8.93") as version:
                configure_pytorch3d_cuda(env)
                self.assertEqual(env["FORCE_CUDA"], "1")
                self.assertNotIn("PYTORCH3D_NO_EXTENSION", env)
                self.assertNotIn("PYTORCH3D_FORCE_NO_CUDA", env)
                with self.assertRaisesRegex(RuntimeError, "架构"):
                    configure_pytorch3d_cuda({})
                version.return_value = "Cuda compilation tools, release 12.7, V12.7.1"
                with self.assertRaisesRegex(RuntimeError, "版本"):
                    configure_pytorch3d_cuda(env)
                version.return_value = "Cuda compilation tools, release 12.8, V12.8.93"
                nvcc.unlink()
                with self.assertRaisesRegex(RuntimeError, "编译器"):
                    configure_pytorch3d_cuda(env)
                torch.version.cuda = None
                with self.assertRaisesRegex(RuntimeError, "Toolkit"):
                    configure_pytorch3d_cuda(env)

    def test_native_extension_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pytorch3d.whl"
            native = "pytorch3d/_C" + EXTENSION_SUFFIXES[0]
            for files, valid in (({"pytorch3d/__init__.py": ""}, False),
                                 ({native: ""}, False),
                                 ({native: "native-placeholder"}, True)):
                with zipfile.ZipFile(path, "w") as archive:
                    for name, value in files.items():
                        archive.writestr(name, value)
                if valid:
                    check_pytorch3d_wheel(path)
                else:
                    with self.assertRaisesRegex(RuntimeError, "原生"):
                        check_pytorch3d_wheel(path)
