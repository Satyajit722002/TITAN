"""Run from TITAN/tests. No dataset or GPU allocation; real GPU smoke tests follow."""
import sys
import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
for p in ('configs','src/engine','src/optimizers','scripts'):
    sys.path.insert(0,str(ROOT/p))
from training_config import TrainingConfig, get_training_config
from optimizer import build_optimizer
from checkpoint_manager import CheckpointManager

EXPECTED = {'convnext_tiny':(24,0,True,False,'contiguous'), 'convnext_small':(12,4,True,True,'contiguous'), 'swin_tiny':(16,0,True,False,'channels_last'), 'swin_small':(16,0,False,False,'contiguous')}
class Compatibility(unittest.TestCase):
    def test_profiles(self):
        for model, expected in EXPECTED.items():
            with self.subTest(model=model):
                c=get_training_config(model,profile='optimized')
                self.assertEqual((c.batch_size,c.num_workers,c.pin_memory,c.persistent_workers,c.memory_layout),expected)
                self.assertEqual((c.optimizer_implementation,c.precision),('fused','fp32'))
                self.assertEqual(get_training_config(model).optimizer_implementation,'standard')
    def test_legacy_config_and_checkpoint_guard(self):
        c=get_training_config('convnext_tiny',device='cpu')
        old=c.to_dict(); old.pop('optimizer_implementation'); old.pop('memory_layout')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json'; p.write_text(json.dumps(old))
            self.assertEqual(TrainingConfig.load(p),c)
            m=CheckpointManager(c,output_dir=d)
            m.validate_resume_config(old)
            with self.assertRaises(ValueError): m.validate_resume_config(dict(old,batch_size=999))
    def test_cpu_fused_rejected(self):
        with self.assertRaises(ValueError): get_training_config('swin_tiny',profile='optimized',device='cpu')
    def test_optimizer_groups_and_update(self):
        c=get_training_config('convnext_tiny',device='cpu')
        model=nn.Sequential(nn.Linear(4,8),nn.LayerNorm(8),nn.Linear(8,2))
        opt,summary=build_optimizer(model,c)
        self.assertFalse(opt.defaults['fused'])
        self.assertIn('0.bias',summary['no_decay_names'])
        self.assertIn('1.weight',summary['no_decay_names'])
        before=model[0].weight.detach().clone()
        model(torch.ones(2,4)).square().mean().backward(); opt.step()
        self.assertFalse(torch.equal(before,model[0].weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
    def test_fused_flag_forwarded(self):
        c=get_training_config('swin_tiny',profile='optimized')
        with patch('optimizer.torch.optim.AdamW') as factory:
            build_optimizer(nn.Linear(4,2),c)
            self.assertIs(factory.call_args.kwargs['fused'],True)
    def test_cli_and_loaders(self):
        import train
        for model,expected in EXPECTED.items():
            with self.subTest(model=model), patch.object(sys,'argv',['train.py','--model',model,'--profile','optimized','--device','cuda:0','--smoke-test']):
                c=train.resolve_config(train.parse_arguments())
                self.assertEqual((c.batch_size,c.num_workers,c.pin_memory,c.persistent_workers,c.memory_layout),expected)
                with patch.object(train,'build_datasets',return_value=(list(range(40)),list(range(20)),[])):
                    a,b=train.build_training_loaders(c,True)
                self.assertEqual((a.batch_size,a.num_workers,a.pin_memory,a.persistent_workers),expected[:4])
                self.assertEqual(len(a.dataset),32); self.assertEqual(len(b.dataset),16)
        with patch.object(sys,'argv',['train.py','--resume','example','--profile','optimized']):
            with self.assertRaises(ValueError): train.resolve_config(train.parse_arguments())
    def test_batch_layout(self):
        from trainer import TrainingEngine
        from validator import ValidationEngine
        for layout,fmt in [('contiguous',torch.contiguous_format),('channels_last',torch.channels_last)]:
            c=get_training_config('swin_tiny',device='cpu',memory_layout=layout)
            batch={'image':torch.randn(2,3,32,32),'label':torch.tensor([0,1])}
            for cls in (TrainingEngine,ValidationEngine):
                obj=cls.__new__(cls); obj.config=c; obj.device=torch.device('cpu')
                x,y=obj.prepare_batch(batch)
                self.assertTrue(x.is_contiguous(memory_format=fmt)); self.assertTrue(torch.equal(x,batch['image'])); self.assertTrue(torch.equal(y,batch['label']))
if __name__=='__main__': unittest.main(verbosity=2)
