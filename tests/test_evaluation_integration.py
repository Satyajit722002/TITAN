import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from configs.evaluation_config import EvaluationConfig
from src.evaluation.evaluation_engine import evaluate,collect_predictions
from src.evaluation.architecture_comparison import compare_architectures,export_comparison
from src.evaluation.classification_metrics import EvaluationMetrics

class Toy(torch.nn.Module):
    def forward(self,x):
        return torch.zeros(len(x),100)

class IntegrationTests(unittest.TestCase):
    def test_full_synthetic_report(self):
        c=EvaluationConfig('convnext_tiny','convnext_tiny_test')
        mapping=[i//5 for i in range(100)]
        m=dict(fine_names=[f'f{i}' for i in range(100)],coarse_names=[f'c{i}' for i in range(20)],fine_to_coarse=mapping)
        def batches():
            for start in range(0,10000,100):
                y=torch.arange(100)
                yield dict(image=torch.zeros(100,3,32,32),label=y,coarse_label=y//5,index=torch.arange(start,start+100))
        exp=SimpleNamespace(status='completed',completed_epochs=100,scheduled_epochs=100)
        loaded=SimpleNamespace(model=Toy(),metadata=dict(best_epoch=80,parameter_count=100))
        with tempfile.TemporaryDirectory() as d, patch('src.evaluation.evaluation_engine.resolve_experiment',return_value=(exp,None)), patch('src.evaluation.evaluation_engine.build_test_loader',return_value=(batches(),m)), patch('src.evaluation.evaluation_engine.load_checkpoint',return_value=loaded):
            out=Path(d)/'run'; r=evaluate(c,out)
            self.assertEqual(r['top1_accuracy'],1); self.assertEqual(r['top5_accuracy'],5); self.assertEqual(r['coarse_accuracy'],5)
            self.assertEqual(r['within_superclass_errors'],400); self.assertEqual(r['cross_superclass_errors'],9500)
            self.assertEqual(json.loads((out/'evaluation_summary.json').read_text())['record'],r)
            self.assertTrue((out/'evaluation_report.html').is_file())
            self.assertEqual(len(list(out.rglob('*.png'))),5)
            comparison=compare_architectures([r]); export_comparison(comparison,Path(d)/'comparison')
            self.assertEqual(comparison['finished_accuracy_order'],['convnext_tiny'])
    def test_gpu_guard_required(self):
        c=EvaluationConfig('convnext_tiny','convnext_tiny_test',device='cuda:0')
        with self.assertRaises(RuntimeError): collect_predictions(Toy(),[],{},c)
    def test_stable_top5(self):
        m=EvaluationMetrics(expected_samples=2); m.update(torch.zeros(2,100),torch.tensor([4,99])); self.assertEqual(m.compute()['top5_accuracy'],50)
