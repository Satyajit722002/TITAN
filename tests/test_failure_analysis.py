import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.evaluation.failure_analysis import analyze_failures, export_failures

class FailureTests(unittest.TestCase):
    def run_analysis(self, **kw):
        args=dict(probabilities=[[.95,.01,.01,.01,.01,.01],[.01,.95,.01,.01,.01,.01],[.01,.01,.95,.01,.01,.01]],labels=[0,0,5],indices=[0,1,2],fine_names=list('abcdef'),fine_to_coarse=[0,0,1,1,2,2],expected_samples=3)
        args.update(kw); return analyze_failures(**args)
    def test_counts(self):
        r=self.run_analysis(); self.assertEqual((r['errors'],r['within_superclass_errors'],r['cross_superclass_errors'],r['high_confidence_errors'],r['top5_failures']),(2,1,1,2,1))
    def test_ranking(self):
        r=self.run_analysis(); self.assertEqual([x['index'] for x in r['failures']],[1,2]); self.assertEqual(r['difficult_samples'][0]['index'],1)
    def test_duplicate(self):
        with self.assertRaises(ValueError): self.run_analysis(indices=[0,0,2])
    def test_coverage(self):
        with self.assertRaises(ValueError): self.run_analysis(indices=[0,1,3])
    def test_invalid(self):
        for kw in [dict(labels=[0,0,6]),dict(fine_to_coarse=[0]*5),dict(probabilities=np.ones((3,6))),dict(low_confidence_threshold=.99)]:
            with self.assertRaises(ValueError): self.run_analysis(**kw)
    def test_no_errors(self):
        self.assertEqual(self.run_analysis(labels=[0,1,2])['failures'],[])
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.run_analysis(); self.assertEqual(len(export_failures(r,d)),5); self.assertEqual(len(list(Path(d).iterdir())),5)
            with self.assertRaises(FileExistsError): export_failures(r,d)
