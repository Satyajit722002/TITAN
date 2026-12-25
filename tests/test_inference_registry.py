import json
import tempfile
import unittest
from pathlib import Path
from configs.inference_config import InferenceConfig
from src.inference.model_registry import ModelRegistry

class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = ModelRegistry(self.root)
        self.config = InferenceConfig('convnext_tiny', 'convnext_tiny_test')
    def create(self, status='completed', best=True):
        folder = self.root / 'outputs/training/experiments/convnext_tiny_test'
        folder.mkdir(parents=True)
        (folder/'config.json').write_text(json.dumps(dict(model_name='convnext_tiny', epochs=100)))
        (folder/'summary.json').write_text(json.dumps(dict(status=status, completed_epochs=2 if status=='interrupted' else 100)))
        ck = self.root/'checkpoints/training/convnext_tiny_test'
        ck.mkdir(parents=True)
        (ck/'latest.pt').touch()
        if best: (ck/'best.pt').touch()
    def test_empty(self):
        self.assertEqual(self.registry.list_models(), [])
    def test_ready(self):
        self.create()
        self.assertTrue(self.registry.list_models()[0]['inference_ready'])
        self.assertEqual(self.registry.resolve(self.config)[1].name,'best.pt')
        json.dumps(self.registry.list_models())
    def test_partial(self):
        self.create('interrupted')
        self.assertFalse(self.registry.list_models()[0]['inference_ready'])
        with self.assertRaises(ValueError): self.registry.resolve(self.config)
        self.registry.resolve(InferenceConfig('convnext_tiny','convnext_tiny_test',allow_partial=True))
    def test_missing_best(self):
        self.create(best=False)
        with self.assertRaises(FileNotFoundError): self.registry.resolve(self.config)
    def test_gpu_guard(self):
        self.create()
        with self.assertRaises(RuntimeError): self.registry.load(InferenceConfig('convnext_tiny','convnext_tiny_test',device='cuda:0'))
    def test_missing_experiment(self):
        with self.assertRaises(FileNotFoundError): self.registry.resolve(self.config)
