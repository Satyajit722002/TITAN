import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from configs.inference_config import InferenceConfig
from src.inference.model_cache import ModelCache

class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.loads = 0
    def resolve(self, config):
        p = self.root / config.experiment_id
        if not p.exists(): p.write_bytes(b'weights')
        return None,p
    def load(self, config, **kwargs):
        self.loads += 1
        return object()

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = Registry(self.tmp.name)
        self.cache = ModelCache(self.registry, cpu_capacity=1)
        self.a = InferenceConfig('convnext_tiny','convnext_tiny_a')
        self.b = replace(self.a, experiment_id='convnext_tiny_b')
    def test_hit(self):
        with self.cache.acquire(self.a) as a: pass
        with self.cache.acquire(self.a) as b: self.assertIs(a,b)
        self.assertEqual(self.registry.loads,1)
    def test_eviction(self):
        with self.cache.acquire(self.a): pass
        with self.cache.acquire(self.b): pass
        self.assertEqual(self.cache.stats()['evictions'],1)
    def test_active(self):
        with self.cache.acquire(self.a):
            self.cache.clear()
            with self.assertRaises(RuntimeError):
                with self.cache.acquire(self.b): pass
        self.assertEqual(self.cache.stats()['active_leases'],0)
    def test_exception(self):
        with self.assertRaises(ValueError):
            with self.cache.acquire(self.a): raise ValueError()
        self.cache.clear()
        self.assertEqual(self.cache.stats()['resident'],0)
    def test_changed(self):
        with self.cache.acquire(self.a): pass
        self.registry.resolve(self.a)[1].write_bytes(b'new weights')
        with self.cache.acquire(self.a): pass
        self.assertEqual(self.registry.loads,2)
    def test_guard(self):
        with self.assertRaises(RuntimeError):
            with self.cache.acquire(replace(self.a,device='cuda:0')): pass
    def test_lru(self):
        cache = ModelCache(self.registry)
        c = replace(self.a,experiment_id='convnext_tiny_c')
        for config in (self.a,self.b,self.a,c,self.a):
            with cache.acquire(config): pass
        self.assertEqual(self.registry.loads,3)
