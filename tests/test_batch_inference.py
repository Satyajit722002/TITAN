import unittest
from types import SimpleNamespace
import torch
from configs.inference_config import InferenceConfig
from src.inference.batch_inference import BatchInferenceEngine

class Model(torch.nn.Module):
    def __init__(self, bad=None):
        super().__init__(); self.calls=[]; self.bad=bad
    def forward(self,x):
        assert not torch.is_grad_enabled() and not self.training
        self.calls.append(len(x))
        out=torch.zeros(len(x),100)
        out.scatter_(1,x[:,0,0,0].long().unsqueeze(1),10)
        if self.bad=='shape': return out[:,:99]
        if self.bad=='nan': out[0,0]=float('nan')
        return out

class Tests(unittest.TestCase):
    def engine(self,bad=None,**kwargs):
        model=Model(bad)
        def preprocess(s):
            if s<0: raise ValueError('invalid image')
            return torch.full((3,32,32),float(s)),{'source':s}
        return BatchInferenceEngine(InferenceConfig('convnext_tiny','convnext_tiny_test',batch_size=2,**kwargs),registry=SimpleNamespace(load=lambda *a,**k:SimpleNamespace(model=model,metadata={})),preprocessor=SimpleNamespace(preprocess=preprocess))
    def test_chunks_order(self):
        e=self.engine(); r=e.predict_batch(iter([4,2,8,1,3])); self.assertEqual(e.model.calls,[2,2,1]); self.assertEqual([p['predicted_class_index'] for p in r['predictions']],[4,2,8,1,3]); self.assertEqual(r['samples'],5)
    def test_single_parity(self):
        e=self.engine(); self.assertEqual(e.predict(7)['probabilities'],e.predict_batch([7])['predictions'][0]['probabilities'])
    def test_empty(self):
        with self.assertRaises(ValueError): self.engine().predict_batch([])
    def test_invalid_image(self):
        with self.assertRaises(ValueError): self.engine().predict_batch([1,2,-1])
    def test_invalid_output(self):
        for bad in ('shape','nan'):
            with self.assertRaises(ValueError): self.engine(bad).predict_batch([1,2])
    def test_timing(self):
        r=self.engine().predict_batch([1,2,3]); self.assertGreater(r['throughput_img_s'],0); self.assertEqual(r['forward_latency_ms'],sum(b['forward_latency_ms'] for b in r['batches']))
    def test_cuda_guard(self):
        with self.assertRaises(RuntimeError): self.engine(device='cuda:0')
