"""验证历史 wheel 清单与统一源码构建计划的覆盖关系。"""
import json
from pathlib import Path
import unittest
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]


class ComponentTest(unittest.TestCase):
    """全量组件登记的静态回归。"""

    def test_coverage(self):
        """每个历史 wheel 家族都有构建目标。"""
        components = json.loads((ROOT / "library/components.json").read_text(encoding="utf-8"))["components"]
        manifest = json.loads((ROOT / "sindre_ext/manifest.json").read_text(encoding="utf-8"))
        names = {canonicalize_name(c["name"]) for c in components}
        self.assertEqual(len(names), len(components))
        self.assertEqual(len(components), 25)
        external = manifest["external_components"]
        self.assertEqual(len(external), 10)
        self.assertEqual(set(manifest["extensions"]), {c["name"] for c in components})
        self.assertFalse(names & {canonicalize_name(name) for name in external})
        self.assertNotIn("igl", manifest["extensions"])
        for component in components:
            self.assertTrue(set(component.get("requires", [])) <= {c["name"] for c in components})
        self.assertEqual(manifest['extensions']['nvdiffrec'], 'nvdiffrec_render')
        self.assertEqual(manifest['extensions']['bitsandbytes'], 'bitsandbytes')
        for asset in manifest["assets"]:
            if asset["kind"] == "wheel":
                dist = canonicalize_name(parse_wheel_filename(asset["name"])[0])
                if dist.startswith(("spconv-cu", "cumm-cu")):
                    dist = dist.split("-cu")[0]
                self.assertIn(dist, names | {canonicalize_name(name) for name in external})
        for component in components:
            self.assertEqual(manifest["extensions"][component["name"]], component["module"])
            if "repo" in component["source"]:
                self.assertRegex(component["source"]["ref"], r"^[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
