import unittest
import tempfile
import json
from pathlib import Path
import torch
from configs.evaluation_config import EvaluationConfig
from src.evaluation.checkpoint_discovery import discover_experiments
from src.evaluation.checkpoint_loader import load_checkpoint

class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.id = 'swin_tiny_test'
        self.report = self.root / 'outputs/training/experiments' / self.id
        self.report.mkdir(parents=True)
        self.path = self.root / 'checkpoints/training' / self.id / 'best.pt'
        self.path.parent.mkdir(parents=True)
        self.saved = dict(model_name='swin_tiny', epochs=100, num_classes=100, image_size=32, drop_path_rate=.1, optimizer_implementation='fused')
        (self.report/'config.json').write_text(json.dumps(self.saved))
        self.summary = dict(status='early_stopped', completed_epochs=80, best_epoch=65, best_accuracy=65.1)
        self.write_summary()
        self.payload = dict(checkpoint_version=1, model_name='swin_tiny', config=self.saved, epoch=65, best_epoch=65, best_accuracy=65.1, model_state_dict=torch.nn.Linear(2,100).state_dict())
        self.save()
    def write_summary(self):
        (self.report/'summary.json').write_text(json.dumps(self.summary))
    def save(self):
        torch.save(self.payload,self.path)
    def load(self, **kw):
        return load_checkpoint(EvaluationConfig('swin_tiny',self.id,**kw),self.root,factory=lambda **_:torch.nn.Linear(2,100))
    def test_discovery(self):
        self.assertTrue(discover_experiments(self.root)[0].finished)
    def test_load(self):
        loaded=self.load()
        self.assertFalse(loaded.model.training)
        self.assertFalse(any(p.requires_grad for p in loaded.model.parameters()))
        self.assertTrue(torch.equal(loaded.model.weight,self.payload['model_state_dict']['weight']))
    def test_partial(self):
        self.summary['status']='interrupted'; self.write_summary()
        with self.assertRaises(ValueError): self.load()
        self.assertFalse(self.load(allow_partial=True).metadata['training_finished'])
    def test_mismatch(self):
        self.payload['model_name']='convnext_tiny'; self.save()
        with self.assertRaises(ValueError): self.load()
    def test_bad_weights(self):
        self.payload['model_state_dict']['weight'][0,0]=float('nan'); self.save()
        with self.assertRaises(ValueError): self.load()
    def test_strict(self):
        del self.payload['model_state_dict']['bias']; self.save()
        with self.assertRaises(RuntimeError): self.load()
    def test_cuda_guard(self):
        with self.assertRaises(RuntimeError): self.load(device='cuda:0')
    def test_missing_latest(self):
        with self.assertRaises(FileNotFoundError): self.load(checkpoint='latest')
