import unittest,tempfile,json
from pathlib import Path
import torch
from configs.evaluation_config import EvaluationConfig
from src.evaluation.evaluation_engine import collect_predictions
from src.evaluation.evaluation_report import write_report
class Model(torch.nn.Module):
    def forward(self,x):
        y=torch.zeros(len(x),100); y[:,0]=10; return y
class TestPipeline(unittest.TestCase):
    def test_collect(self):
        c=EvaluationConfig('convnext_tiny','convnext_tiny_test'); b=dict(image=torch.zeros(2,3,32,32),label=torch.tensor([0,1]),coarse_label=torch.tensor([0,0]),index=torch.arange(2)); m=dict(fine_to_coarse=[i//5 for i in range(100)])
        r,p,y,i,t=collect_predictions(Model(),[b],m,c,expected_samples=2); self.assertEqual(r['top1_accuracy'],50); self.assertEqual(p.shape,(2,100))
        with self.assertRaises(ValueError): collect_predictions(Model(),[b,b],m,c,expected_samples=4)
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            write_report(d,dict(status='completed',model_name='<test>'),{}, {}, {}); self.assertIn('&lt;test&gt;', (Path(d)/'evaluation_report.html').read_text()); self.assertEqual(json.loads((Path(d)/'evaluation_summary.json').read_text())['status'],'completed')
            with self.assertRaises(FileExistsError): write_report(d,{}, {}, {}, {})
if __name__=='__main__': unittest.main()
