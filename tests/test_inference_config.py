import unittest
from dataclasses import FrozenInstanceError, replace
from configs.inference_config import InferenceConfig, SUPPORTED_MODELS

class InferenceConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = InferenceConfig('convnext_tiny','convnext_tiny_example')

    def test_defaults(self):
        self.assertEqual((self.config.device,self.config.top_k,self.config.image_size), ('cpu',5,32))
        self.assertFalse(self.config.allow_partial)

    def test_models(self):
        for model in SUPPORTED_MODELS:
            InferenceConfig(model,model+'_example')
        with self.assertRaises(ValueError):
            replace(self.config,model_name='unknown')

    def test_experiment_ids(self):
        for value in ('../bad','swin_tiny_example','convnext_tiny_','convnext_tiny_a/b',None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(self.config,experiment_id=value)

    def test_protocol(self):
        for field,value in [('device','cuda:1'),('checkpoint','latest'),('precision','fp16'),('image_size',224),('num_classes',10)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config,**{field:value})
        replace(self.config,device='cuda:0')

    def test_integer_limits(self):
        for field,value in [('top_k',0),('top_k',101),('batch_size',True),('batch_size',33),('max_image_bytes',0),('max_image_pixels',16000001)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config,**{field:value})

    def test_safety_limits(self):
        for field,value in [('thermal_limit_c',81),('min_free_vram_mib',511),('confidence_threshold',float('nan')),('confidence_threshold',1.1),('allow_partial',1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config,**{field:value})

    def test_immutable_serialization(self):
        with self.assertRaises(FrozenInstanceError):
            self.config.device='cuda:0'
        self.assertEqual(InferenceConfig(**self.config.to_dict()),self.config)
