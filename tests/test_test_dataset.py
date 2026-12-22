import unittest
import numpy as np
import torch
from src.evaluation.test_dataset import validate_test_data, validate_test_batch

class TestDataset(unittest.TestCase):
    def setUp(self):
        self.data = dict(data=np.zeros((10000,3072),dtype=np.uint8), fine_labels=np.repeat(np.arange(100),100), coarse_labels=np.repeat(np.arange(20),500))
    def test_valid(self):
        self.assertEqual(validate_test_data(self.data), [i//5 for i in range(100)])
    def test_bad_shape(self):
        self.data['data']=self.data['data'][:-1]
        with self.assertRaises(ValueError): validate_test_data(self.data)
    def test_bad_distribution(self):
        self.data['fine_labels'][0]=1
        with self.assertRaises(ValueError): validate_test_data(self.data)
    def test_bad_mapping(self):
        c=self.data['coarse_labels']; c[0],c[500]=c[500],c[0]
        with self.assertRaises(ValueError): validate_test_data(self.data)
    def test_batch(self):
        b=dict(image=torch.zeros(2,3,32,32),label=torch.tensor([0,1]),coarse_label=torch.tensor([0,0]),index=torch.tensor([0,1]))
        self.assertEqual(validate_test_batch(b),2)
        with self.assertRaises(ValueError): validate_test_batch(b,2)
        b['image'][0,0,0,0]=float('nan')
        with self.assertRaises(ValueError): validate_test_batch(b)
