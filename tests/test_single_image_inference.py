import unittest
from types import SimpleNamespace
import torch
from configs.inference_config import InferenceConfig
from src.inference.inference_engine import InferenceEngine

class Model(torch.nn.Module):
    def __init__(self, output):
        super().__init__(); self.output=output
    def forward(self, x):
        assert not torch.is_grad_enabled() and not self.training
        assert x.shape == (1,3,32,32)
        return self.output

class Tests(unittest.TestCase):
    def engine(self, output=None, tensor=None, **kwargs):
        c=InferenceConfig('convnext_tiny','convnext_tiny_test',**kwargs)
        model=Model(torch.zeros(1,100) if output is None else output)
        registry=SimpleNamespace(load=lambda *a,**k:SimpleNamespace(model=model,metadata={}))
        pre=SimpleNamespace(preprocess=lambda s:(torch.zeros(3,32,32) if tensor is None else tensor,{}))
        return InferenceEngine(c,registry=registry,preprocessor=pre)
    def test_prediction(self):
        x=torch.zeros(1,100); x[0,7]=10
        r=self.engine(x).predict(b'fake'); self.assertEqual(r['predicted_class_index'],7); self.assertAlmostEqual(sum(r['probabilities']),1,places=6); self.assertFalse(r['low_confidence'])
    def test_tie(self):
        r=self.engine().predict(b'fake'); self.assertEqual(r['predicted_class_index'],0); self.assertTrue(r['low_confidence'])
    def test_shape(self):
        with self.assertRaises(ValueError): self.engine(torch.zeros(1,99)).predict(b'fake')
    def test_nonfinite(self):
        with self.assertRaises(ValueError): self.engine(torch.full((1,100),float('nan'))).predict(b'fake')
    def test_input(self):
        with self.assertRaises(ValueError): self.engine(tensor=torch.zeros(1,32,32)).predict(b'fake')
    def test_cuda_guard(self):
        with self.assertRaises(RuntimeError): self.engine(device='cuda:0')
