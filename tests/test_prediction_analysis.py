import unittest
from configs.inference_config import InferenceConfig
from src.inference.prediction_analysis import PredictionAnalyzer, MEMBERSHIP, GROUPS
class Tests(unittest.TestCase):
    def setUp(self):
        self.a=PredictionAnalyzer(InferenceConfig('convnext_tiny','convnext_tiny_test'), sorted(MEMBERSHIP), sorted(GROUPS))
    def record(self,p):
        i=max(range(100),key=lambda i:p[i]); return dict(probabilities=p,predicted_class_index=i,confidence=p[i])
    def test_mapping(self):
        i=self.a.fine_names.index('tiger'); p=[0.]*100;p[i]=1.;r=self.a.analyze(self.record(p));self.assertEqual(r['superclass'],'large_carnivores');self.assertEqual(r['entropy'],0)
    def test_uniform(self):
        r=self.a.analyze(self.record([.01]*100));self.assertAlmostEqual(r['normalized_entropy'],1);self.assertEqual([x['class_index'] for x in r['top_k']],list(range(5)))
    def test_invalid(self):
        for p in ([0.]*100,[float('nan')]*100,[1.],[-1.]+[2/99]*99):
            with self.assertRaises(ValueError): self.a.analyze(dict(probabilities=p))
    def test_inconsistent(self):
        with self.assertRaises(ValueError): self.a.analyze(dict(probabilities=[.01]*100,predicted_class_index=1,confidence=.01))
    def test_thresholds(self):
        for v,c in [(.49,'low'),(.5,'moderate'),(.8,'high')]:
            r=self.a.analyze(self.record([v]+[(1-v)/99]*99));self.assertEqual(r['confidence_category'],c);self.assertAlmostEqual(r['prediction_margin'],v-(1-v)/99)
    def test_metadata(self):
        with self.assertRaises(ValueError): PredictionAnalyzer(self.a.config,['x']*100,sorted(GROUPS))
    def test_batch(self):
        r=self.record([.01]*100);out=self.a.analyze_batch(dict(predictions=[r,r],samples=2));self.assertEqual(len(out['predictions']),2);self.assertNotIn('top_k',r)
if __name__=='__main__': unittest.main()
