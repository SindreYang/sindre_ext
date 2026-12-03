"""无 GPU 环境下验证惰性导入、历史归档与校验机制。"""
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sindre_ext
from sindre_ext import manager


class ManagerTest(unittest.TestCase):
    """管理入口的离线回归测试。"""

    def test_lazy_import(self):
        """确认导入管理入口不会加载 Torch。"""
        self.assertNotIn("torch", sys.modules)
        self.assertIn("diso", sindre_ext.get_extensions())

    def test_alias(self):
        """确认统一导入返回原始模块对象。"""
        with patch("importlib.import_module", return_value=object()) as load:
            module = sindre_ext.__getattr__("diso")
            load.assert_called_once_with("diso")
            self.assertIs(module, sindre_ext.diso)
            del sindre_ext.diso

    def test_manifest(self):
        """确认所有资源均唯一且可安全归档。"""
        assets = manager._manifest()["assets"]
        paths = [manager._path(a, Path("root")) for a in assets]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(len(assets), 47)
        self.assertTrue(all(a["environment"] is None for a in assets))

    def test_download(self):
        """验证下载校验及缓存命中。"""
        data = b"example"
        asset = dict(name="demo.pth", tag="1", kind="model", size=len(data),
                     sha256=hashlib.sha256(data).hexdigest(), url="https://example.invalid")
        with tempfile.TemporaryDirectory() as root, patch.object(manager, "_manifest", return_value={"assets":[asset]}), patch.object(manager, "urlopen", return_value=io.BytesIO(data)) as request:
            path = manager.download(root=root)[0]
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(manager.download(root=root), [path])
            request.assert_called_once()

    def test_corrupt_download(self):
        """拒绝损坏文件且清理临时文件。"""
        asset = dict(name="demo.pth", tag="1", kind="model", size=3,
                     sha256="0"*64, url="https://example.invalid")
        with tempfile.TemporaryDirectory() as root, patch.object(manager, "_manifest", return_value={"assets":[asset]}), patch.object(manager, "urlopen", return_value=io.BytesIO(b"bad")):
            with self.assertRaises(RuntimeError):
                manager.download(root=root)
            self.assertFalse(any(p.is_file() for p in Path(root).rglob("*")))

    def test_exact_wheel_download(self):
        """精确文件名只下载指定平台的 wheel。"""
        asset = {"kind": "wheel", "name": "diso-0.1.4-cp312-cp312-win_amd64.whl"}
        self.assertTrue(manager._matches(asset["name"], asset))
        self.assertFalse(manager._matches("diso-0.1.4-cp312-cp312-linux_x86_64.whl", asset))

    def test_legacy_guard(self):
        """未知 ABI 的旧包不允许自动安装。"""
        with patch.object(manager, "get_environment", return_value={}), patch.object(manager.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                manager.install("diso")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
