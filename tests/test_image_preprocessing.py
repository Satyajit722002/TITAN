import io,json,tempfile,unittest
from pathlib import Path
from PIL import Image
import torch
from configs.inference_config import InferenceConfig
from src.inference.image_preprocessing import ImagePreprocessor, ImageValidationError

def encoded(fmt='PNG',mode='RGB',size=(40,20)):
    b=io.BytesIO(); Image.new(mode,size,0).save(b,format=fmt); return b.getvalue()

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'stats.json'; self.path.write_text(json.dumps({'normalization':{'mean':[.5]*3,'std':[.25]*3}}))
    def processor(self,**kw):
        return ImagePreprocessor(InferenceConfig('convnext_tiny','convnext_tiny_test',**kw),self.path)
    def test_tensor(self):
        t,m=self.processor().preprocess(encoded()); self.assertEqual(tuple(t.shape),(3,32,32)); self.assertEqual(t.dtype,torch.float32); self.assertTrue(torch.equal(t,torch.full_like(t,-2))); self.assertEqual(m['original_width'],40)
    def test_formats(self):
        for fmt in ('JPEG','PNG','WEBP'):
            with self.subTest(fmt=fmt): self.assertEqual(self.processor().preprocess(encoded(fmt))[1]['format'],fmt)
    def test_grayscale(self):
        self.assertEqual(self.processor().preprocess(encoded(mode='L'))[0].shape[0],3)
    def test_invalid(self):
        for data in (b'',b'bad',encoded('BMP'),encoded()[:30]):
            with self.assertRaises(ImageValidationError): self.processor().preprocess(data)
    def test_limits(self):
        for kw in ({'max_image_bytes':10},{'max_image_pixels':100}):
            with self.assertRaises(ImageValidationError): self.processor(**kw).preprocess(encoded())
    def test_animation(self):
        b=io.BytesIO(); Image.new('RGB',(8,8),'red').save(b,format='PNG',save_all=True,append_images=[Image.new('RGB',(8,8),'blue')]);
        with self.assertRaises(ImageValidationError): self.processor().preprocess(b.getvalue())
    def test_path_determinism(self):
        p=Path(self.tmp.name)/'image.png'; p.write_bytes(encoded()); proc=self.processor(); self.assertTrue(torch.equal(proc.preprocess(p)[0],proc.preprocess(p.read_bytes())[0]))
