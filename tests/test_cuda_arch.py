"""CUDA 二进制架构审计的离线测试。"""
import unittest

from scripts.audit_cuda_arch import covers, parse_arches


class ArchitectureAuditTest(unittest.TestCase):
    def test_parse_cuda_image_names(self):
        text = "ELF file 1: kernel.1.sm_80.cubin\nELF file 2: kernel.2.sm_120.cubin\nPTX file 1: kernel.compute_120.ptx\nELF file 3: kernel.sm_90a.cubin"
        self.assertEqual(parse_arches(text), ["120", "80", "90a"])

    def test_compatible_major_only(self):
        self.assertTrue(covers(["80"], 86))
        self.assertTrue(covers(["80"], 89))
        self.assertFalse(covers(["89"], 86))
        self.assertFalse(covers(["89"], 120))
        self.assertTrue(covers(["120"], 120))
        self.assertFalse(covers(["120a"], 120))
        self.assertFalse(covers([], 120))


if __name__ == "__main__":
    unittest.main()
