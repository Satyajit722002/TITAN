import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.evaluation.confusion_analysis import analyze_confusion, export_confusion

class TestConfusion(unittest.TestCase):
    def test_counts(self):
        r=analyze_confusion([[8,2],[1,9]],['a','b'],20)
        self.assertEqual(r['accuracy_percent'],85)
        self.assertEqual(r['top_confusions'][0]['count'],2)
        self.assertEqual(r['accuracy_ranking'][0]['name'],'b')
    def test_normalization(self):
        r=analyze_confusion([[8,2],[1,9]],['a','b'])
        np.testing.assert_allclose(np.sum(r['row_normalized'],axis=1),1)
        np.testing.assert_allclose(np.sum(r['column_normalized'],axis=0),1)
        self.assertAlmostEqual(np.sum(r['global_normalized']),1)
    def test_zero_support(self):
        r=analyze_confusion([[4,0],[0,0]],['a','b'])
        self.assertIsNone(r['per_class'][1]['accuracy'])
        self.assertEqual(r['row_normalized'][1],[0,0])
    def test_invalid(self):
        for a in ([[1,-1],[0,1]],[[1.5,0],[0,1]],[[1,2]],[[0,0],[0,0]]):
            with self.assertRaises(ValueError): analyze_confusion(a,['a','b'])
        with self.assertRaises(ValueError): analyze_confusion([[1,0],[0,1]],['a','a'])
    def test_expected_count(self):
        with self.assertRaises(ValueError): analyze_confusion([[1]],['a'],2)
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            export_confusion([[8,2],[1,9]],['a','b'],d)
            self.assertEqual(len(list(Path(d).iterdir())),6)
            self.assertGreater((Path(d)/'confusion_heatmap.png').stat().st_size,0)
            with self.assertRaises(FileExistsError): export_confusion([[8,2],[1,9]],['a','b'],d)
    def test_cifar_shape(self):
        r=analyze_confusion(np.eye(100,dtype=int)*100,[str(i) for i in range(100)],10000)
        self.assertEqual(r['accuracy_percent'],100)
        self.assertEqual(r['top_confusions'],[])
