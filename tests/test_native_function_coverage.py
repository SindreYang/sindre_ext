"""静态检查：新增登记扩展时必须同步增加函数验收；不代表 GPU 测试通过。"""
import ast
import json
from pathlib import Path
import unittest


class TestNativeFunctionCoverage(unittest.TestCase):
    def test_registered_extensions_have_operator_checks(self):
        root = Path(__file__).resolve().parents[1]
        registered = set(json.loads(
            (root / "sindre_ext" / "manifest.json").read_text(encoding="utf-8")
        )["extensions"])
        tree = ast.parse((root / "tests" / "native_smoke.py").read_text(encoding="utf-8"))
        cases = [
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "mark_pass"
            and node.args and isinstance(node.args[0], ast.Constant)
        ]
        self.assertEqual(len(cases), len(set(cases)), "重复模块验收标记")
        self.assertEqual(set(cases), registered, "登记组件必须具备对应函数测试")
