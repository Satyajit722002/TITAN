import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.evaluation.class_performance import analyze_class_performance, export_class_performance

class TestClassPerformance(unittest.TestCase):
    def setUp(self):
        self.a=[[3,2,1],[1,4,0],[0,2,5]]
        self.args=(self.a,['a','b','c'],['x','y'],[0,0,1])
    def test_counts(self):
        r=analyze_class_performance(*self.args,expected_samples=18)
        self.assertEqual(r['coarse_confusion'],[[10,1],[2,5]])
        self.assertEqual((r['fine_correct'],r['within_superclass_errors'],r['cross_superclass_errors']),(12,3,3))
    def test_metrics(self):
        r=analyze_class_performance(*self.args)['fine']['per_class'][0]
        self.assertAlmostEqual(r['precision'],.75); self.assertAlmostEqual(r['recall'],.5); self.assertAlmostEqual(r['f1'],.6)
    def test_mapping(self):
        for m in ([0,0,0],[0,1,2],[0.,0.,1.],[0,1]):
            with self.assertRaises(ValueError): analyze_class_performance(*self.args[:3],m)
    def test_invalid_counts(self):
        with self.assertRaises(ValueError): analyze_class_performance(*self.args,expected_samples=19)
    def test_zero_support(self):
        r=analyze_class_performance([[1,0],[0,0]],['a','b'],['x','y'],[0,1]); self.assertEqual(r['fine']['per_class'][1]['f1'],0)
    def test_cifar(self):
        r=analyze_class_performance(np.eye(100,dtype=int)*100,[str(i) for i in range(100)],[str(i) for i in range(20)],np.repeat(np.arange(20),5),10000); self.assertEqual(r['coarse']['accuracy_percent'],100)
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            export_class_performance(*self.args,d); self.assertEqual(len(list(Path(d).iterdir())),5)
            with self.assertRaises(FileExistsError): export_class_performance(*self.args,d)
