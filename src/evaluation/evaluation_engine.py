"""Single-pass evaluation with explicit checkpoint and sample coverage."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from .checkpoint_loader import load_checkpoint
from .checkpoint_discovery import resolve_experiment
from .test_dataset import build_test_loader, validate_test_batch
from .classification_metrics import EvaluationMetrics
from .confusion_analysis import export_confusion
from .class_performance import export_class_performance
from .calibration_analysis import analyze_calibration, export_calibration
from .failure_analysis import analyze_failures, export_failures
from .evaluation_report import write_report

@torch.inference_mode()
def collect_predictions(model, loader, manifest, config, guard=None, expected_samples=10000):
    if config.device != 'cpu' and guard is None:
        raise RuntimeError('GPU safety guard required')
    model.eval(); metrics=EvaluationMetrics(expected_samples=expected_samples)
    probs=[]; labels=[]; indices=[]; count=0; elapsed=0.; batches=0
    mapping=torch.tensor(manifest['fine_to_coarse'])
    for batch in loader:
        n=validate_test_batch(batch,count)
        if not torch.equal(mapping[batch['label']],batch['coarse_label']): raise ValueError('Coarse label mismatch')
        if guard: guard(config)
        x=batch['image'].to(config.device)
        if manifest.get('memory_layout') == 'channels_last': x=x.contiguous(memory_format=torch.channels_last)
        if config.device!='cpu': torch.cuda.synchronize()
        start=time.perf_counter(); logits=model(x)
        if config.device!='cpu': torch.cuda.synchronize()
        elapsed+=time.perf_counter()-start; batches+=1
        if logits.shape!=(n,100) or logits.dtype!=torch.float32: raise ValueError('Invalid model output')
        logits=logits.cpu(); metrics.update(logits,batch['label'])
        probs.append(logits.double().softmax(1).numpy()); labels.append(batch['label'].numpy()); indices.append(batch['index'].numpy()); count+=n
        if guard: guard(config)
    result=metrics.compute()
    return result,np.concatenate(probs),np.concatenate(labels),np.concatenate(indices),dict(images_per_second=count/elapsed,mean_batch_time_ms=elapsed*1000/batches)

def evaluate(config, output_dir, guard=None):
    if config.checkpoint!='best': raise ValueError('Best validation checkpoint required')
    experiment,path=resolve_experiment(config)
    if experiment.status in ('running','unknown'): raise ValueError('Do not evaluate active or unknown training runs')
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    loader,m=build_test_loader(config)
    if config.device!='cpu':
        if guard is None: raise RuntimeError('GPU safety guard required')
        guard(config); torch.cuda.reset_peak_memory_stats()
    loaded=load_checkpoint(config,gpu_guard=guard)
    metrics,p,y,i,timing=collect_predictions(loaded.model,loader,{**m, "memory_layout": loaded.metadata.get("memory_layout")},config,guard)
    peak=torch.cuda.max_memory_allocated()/2**20 if config.device!='cpu' else None
    matrix=metrics['confusion_matrix']; names=m['fine_names']; mapping=m['fine_to_coarse']
    export_confusion(matrix,names,out/'confusion',10000)
    classes=export_class_performance(matrix,names,m['coarse_names'],mapping,out/'classes',10000)
    cal=analyze_calibration(p,y,n_bins=config.calibration_bins,expected_samples=10000)
    failures=analyze_failures(p,y,i,names,mapping,expected_samples=10000)
    export_calibration(cal,out/'calibration'); export_failures(failures,out/'failures')
    if failures['errors']!=10000-sum(matrix[j][j] for j in range(100)): raise ValueError('Prediction analysis mismatch')
    protocol=dict(manifest=m,precision=config.precision,device=config.device,batch_size=config.batch_size,calibration_bins=config.calibration_bins,seed=config.seed,num_workers=config.num_workers)
    protocol_id=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    record=dict(model_name=config.model_name,experiment_id=config.experiment_id,split='test',samples=10000,checkpoint='best',protocol_id=protocol_id,completed_epochs=experiment.completed_epochs,scheduled_epochs=experiment.scheduled_epochs,best_epoch=loaded.metadata['best_epoch'],parameters=loaded.metadata['parameter_count'],status=experiment.status,allow_partial=config.allow_partial,peak_allocated_mib=peak,coarse_accuracy=classes['coarse']['accuracy_percent'],**timing)
    record.update({k:metrics[k] for k in ('top1_accuracy','top5_accuracy','macro_f1','weighted_f1','nll')}); record.update({k:cal[k] for k in ('ece','mce','brier_score')}); record.update({k:failures[k] for k in ('high_confidence_errors','within_superclass_errors','cross_superclass_errors')})
    if abs(metrics["top5_accuracy"] - 100*(1-failures["top5_failures"]/10000)) > 1e-8: raise ValueError("Top-5 mismatch")
    if guard: guard(config)
    write_report(out,record,protocol,loaded.metadata,metrics)
    return record
