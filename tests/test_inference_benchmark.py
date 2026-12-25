import unittest
from configs.inference_config import InferenceConfig
from src.inference.inference_benchmark import benchmark,summarize
class Cache:
    def stats(self): return {'active_leases':0}
    def clear(self): pass
class Service:
    cache=Cache()
    def predict(self,*a,**kw): return {'forward_latency_ms':1.,'probabilities':[.01]*100}
    def predict_batch(self,c,s,**kw): return {'samples':len(s),'predictions':[self.predict() for _ in s],'forward_latency_ms':2.}
class Tests(unittest.TestCase):
    def test_summary(self): self.assertEqual(summarize(list(range(1,21)))['p95_ms'],19)
    def test_run(self):
        r=benchmark(InferenceConfig('convnext_tiny','convnext_tiny_test'),b'x',Service(),warmup=0,iterations=2,sizes=(1,4)); self.assertEqual(r['status'],'completed'); self.assertEqual(len(r['batches']),2)
    def test_guard(self):
        with self.assertRaises(RuntimeError): benchmark(InferenceConfig('convnext_tiny','convnext_tiny_test',device='cuda:0'),b'x',Service())
    def test_invalid(self):
        with self.assertRaises(ValueError): benchmark(InferenceConfig('convnext_tiny','convnext_tiny_test'),b'x',Service(),sizes=(0,))
