import tempfile
import unittest
from pathlib import Path
import json
from configs.inference_config import InferenceConfig
from src.inference.prediction_analysis import PredictionAnalyzer, MEMBERSHIP, GROUPS
from src.inference.prediction_history import PredictionHistory

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.h = PredictionHistory(self.root/'history.db')
        self.c = InferenceConfig('convnext_tiny','convnext_tiny_test')
        self.a = PredictionAnalyzer(self.c,sorted(MEMBERSHIP),sorted(GROUPS))
        self.p = dict(model_name=self.c.model_name,experiment_id=self.c.experiment_id,predicted_class_index=0,confidence=1.,probabilities=[1.]+[0.]*99,forward_latency_ms=2.,checkpoint_metadata={'epoch':5},image={'format':'PNG','source_path':'private'})
    def save(self):
        return self.h.save(self.c,self.a,self.p)
    def batch(self):
        return dict(predictions=[dict(self.p,sample_index=i,batch_index=0) for i in range(2)],batches=[dict(batch_index=0,samples=2,forward_latency_ms=3.)],samples=2,checkpoint_metadata={'epoch':5})
    def test_persistence(self):
        r=self.save(); self.assertEqual(PredictionHistory(self.h.path).get(r['prediction_id']),r)
        self.assertNotIn('source_path',r['image'])
    def test_unique_pagination(self):
        a,b=self.save(),self.save(); self.assertNotEqual(a['prediction_id'],b['prediction_id']); self.assertEqual(self.h.list_predictions(limit=1,offset=1),[a])
        self.assertEqual(self.h.list_predictions(model_name='swin_tiny'),[])
    def test_batch(self):
        r=self.h.save_batch(self.c,self.a,self.batch()); self.assertEqual(len(r),2); self.assertEqual(r[0]['latency_scope'],'batch'); self.assertEqual(r[1]['forward_latency_ms'],3.)
    def test_atomic_rejection(self):
        b=self.batch(); b['predictions'][1]['confidence']=0
        with self.assertRaises(ValueError): self.h.save_batch(self.c,self.a,b)
        self.assertEqual(self.h.list_predictions(),[])
    def test_provenance(self):
        self.p['experiment_id']='other'
        with self.assertRaises(ValueError): self.save()
    def test_exports(self):
        r=self.save(); p=self.root/'out.json'; self.assertEqual(self.h.export(p),1); self.assertEqual(json.loads(p.read_text()),[r]); self.assertEqual(self.h.export(self.root/'out.csv'),1)
        with self.assertRaises(FileExistsError): self.h.export(p)
    def test_invalid_pagination(self):
        with self.assertRaises(ValueError): self.h.list_predictions(limit=0)

if __name__=='__main__': unittest.main()
