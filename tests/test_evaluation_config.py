import unittest
from configs.evaluation_config import EvaluationConfig

class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        c = EvaluationConfig('swin_tiny', 'swin_tiny_test')
        self.assertEqual(c.device, 'cpu')
        self.assertFalse(c.pin_memory)
    def test_invalid(self):
        for kw in ({'batch_size':0}, {'device':'cuda:1'}, {'thermal_limit_c':81}, {'min_free_vram_mib':511}, {'checkpoint':'other'}, {'precision':'amp'}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                EvaluationConfig('swin_tiny', 'swin_tiny_test', **kw)
    def test_path(self):
        with self.assertRaises(ValueError):
            EvaluationConfig('swin_tiny', '../test')
