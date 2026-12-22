import unittest
import tempfile
from src.evaluation.architecture_comparison import compare_architectures, export_comparison

def record(**kw):
    return dict(dict(model_name='convnext_tiny',experiment_id='convnext_tiny_test',split='test',samples=10000,checkpoint='best',protocol_id='test-v1',completed_epochs=80,scheduled_epochs=100,best_epoch=65,parameters=27895012,status='early_stopped',top1_accuracy=65,top5_accuracy=90,macro_f1=.65,weighted_f1=.65,coarse_accuracy=80,ece=.1,mce=.2,brier_score=.5,nll=1.2,high_confidence_errors=100,within_superclass_errors=1500,cross_superclass_errors=2000),**kw)
class Tests(unittest.TestCase):
    def test_valid(self): self.assertEqual(compare_architectures([record()])['finished_accuracy_order'],['convnext_tiny'])
    def test_partial(self):
        r=record(status='interrupted'); self.assertRaises(ValueError,compare_architectures,[r]); r['allow_partial']=True; self.assertEqual(compare_architectures([r])['finished_accuracy_order'],[])
    def test_protocol(self): self.assertRaises(ValueError,compare_architectures,[record(),record(model_name='swin_tiny',experiment_id='swin_tiny_test',protocol_id='other')])
    def test_invalid(self):
        for r in [record(samples=9999),record(ece=float('nan')),record(cross_superclass_errors=0),record(status='completed')]: self.assertRaises(ValueError,compare_architectures,[r])
    def test_duplicate(self): self.assertRaises(ValueError,compare_architectures,[record(),record()])
    def test_frontier(self):
        r=record(model_name='swin_tiny',experiment_id='swin_tiny_test',parameters=27000000); self.assertEqual(compare_architectures([record(),r])['parameter_accuracy_frontier'],['swin_tiny'])
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            r=compare_architectures([record()]); self.assertEqual(len(export_comparison(r,d)),3); self.assertRaises(FileExistsError,export_comparison,r,d)
