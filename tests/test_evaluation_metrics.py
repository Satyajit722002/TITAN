import unittest
import torch
import torch.nn.functional as F
from src.evaluation.classification_metrics import EvaluationMetrics

class TestEvaluationMetrics(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[4., 1., 0., -1., -2.], [0., 4., 1., -1., -2.], [4., 1., 0., -1., -2.]])
        self.y = torch.tensor([0, 1, 2])

    def test_known_metrics(self):
        m = EvaluationMetrics(5)
        m.update(self.x, self.y)
        r = m.compute()
        self.assertAlmostEqual(r['top1_accuracy'], 200/3)
        self.assertEqual(r['top5_accuracy'], 100)
        self.assertEqual(r['confusion_matrix'][2][0], 1)
        self.assertAlmostEqual(r['macro_f1'], (2/3+1)/5)

    def test_uneven_batches(self):
        m = EvaluationMetrics(5, expected_samples=3)
        m.update(self.x[:2], self.y[:2]); m.update(self.x[2:], self.y[2:])
        r = m.compute()
        self.assertAlmostEqual(r['nll'], F.cross_entropy(self.x.double(), self.y).item())
        self.assertEqual(r['total_samples'], 3)
        self.assertEqual(r['total_batches'], 2)

    def test_invalid_inputs(self):
        m = EvaluationMetrics(5)
        for x,y in [(self.x, torch.tensor([0,1,5])), (self.x*float('nan'), self.y), (self.x, self.y.float()), (self.x[:0], self.y[:0])]:
            with self.assertRaises(ValueError): m.update(x,y)
        self.assertEqual(m.base.total_samples, 0)

    def test_coverage(self):
        m = EvaluationMetrics(5, expected_samples=2)
        with self.assertRaises(RuntimeError): m.compute()
        with self.assertRaises(ValueError): m.update(self.x,self.y)
        m.update(self.x[:2],self.y[:2]); self.assertEqual(m.compute()['total_samples'],2)

    def test_reset(self):
        m = EvaluationMetrics(5); m.update(self.x,self.y); m.reset()
        with self.assertRaises(RuntimeError): m.compute()

    def test_ties(self):
        m = EvaluationMetrics(5); m.update(torch.zeros(1,5),torch.tensor([0]))
        self.assertEqual(m.compute()['top1_accuracy'],100)

if __name__ == '__main__': unittest.main()
