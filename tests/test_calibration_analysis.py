import unittest
import tempfile
from src.evaluation.calibration_analysis import analyze_calibration, export_calibration

class CalibrationTests(unittest.TestCase):
    def test_perfect(self):
        r=analyze_calibration([[1,0],[0,1]],[0,1]); self.assertEqual(r['ece'],0); self.assertEqual(r['brier_score'],0)
    def test_wrong(self):
        r=analyze_calibration([[1,0]],[1]); self.assertEqual(r['ece'],1); self.assertEqual(r['brier_score'],2); self.assertEqual(r['high_confidence_error_rate'],1)
    def test_calibrated(self):
        r=analyze_calibration([[.75,.25]]*4,[0,0,0,1]); self.assertAlmostEqual(r['ece'],0)
    def test_invalid(self):
        for p,y in [([[.2,.2]],[0]),([[float('nan'),0]],[0]),([[1,0]],[2]),([[1,0]],[0.0])]:
            with self.assertRaises(ValueError): analyze_calibration(p,y)
    def test_count(self):
        with self.assertRaises(ValueError): analyze_calibration([[1,0]],[0],expected_samples=2)
    def test_empty_groups(self):
        r=analyze_calibration([[.6,.4]],[0]); self.assertIsNone(r['incorrect_mean_confidence']); self.assertIsNone(r['high_confidence_error_rate'])
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            r=analyze_calibration([[.6,.4]],[0]); self.assertTrue(all(p.exists() for p in export_calibration(r,d)))
            with self.assertRaises(FileExistsError): export_calibration(r,d)
